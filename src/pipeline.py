import torch
from torch import nn
import ocnn
import pytorch_lightning as pl

from config.global_config import global_config
from src.modules.positional_embedding import PositionalEmbedding
from src.hypernet.triplane import ModulatedNetwork
from src.projecting import remove_component_of_vector


from src.models.ocnn_model_ref import UNet


def position_to_tangent_vec_v2(position, src_point_embd, src_point_position, film_network):
    return film_network(position - src_point_position, src_point_embd)


class MyPipeline(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.learning_rate = global_config.learning_rate
        self.weight_decay = global_config.weight_decay
        # Keep the original buffer name for strict Lightning checkpoint loading.
        self.PE_module_for_PointNet2 = PositionalEmbedding(6)
        self.mapping_PE = PositionalEmbedding(0)
        self.EMBD_DIM = global_config.embedding_dim
        self.film_A = ModulatedNetwork(input_dim=3, embd_dim=self.EMBD_DIM)
        self.film_B = ModulatedNetwork(input_dim=3, embd_dim=self.EMBD_DIM)
        self.backbone_network = UNet(in_channels=4, out_channels=self.EMBD_DIM,
                                     nempty=global_config.octree_nempty)

    def make_prediction(self, input_data, only_return_embedding=False):
        """Query the embedding field, optionally computing the training objective."""
        ret_dict = {}
        input_signal = input_data["vertices"]
        normal_all_verts = input_data["normals"]
        tree = input_data["octree"]
        features = ocnn.modules.InputFeature(feature="LD", nempty=global_config.octree_nempty)
        # The decoders use only the original vertex queries, indexed by source ID.
        queries = torch.cat([input_signal, input_data["batch"][:, None]], dim=1)
        embd_all_verts = self.backbone_network(data=features(tree), octree=tree,
                                               depth=tree.depth, query_pts=queries)
        if only_return_embedding:
            return {"embd_all_verts": embd_all_verts}

        ground_truth_vec = input_data["explog_vec"].clone()  # [N, 3]
        ground_truth_pos = input_data["explog_pos"].clone()  # [N, 3]
        explog_src_idx = input_data["explog_src_idx"].clone() # [N, ]，表示对应的源点索引

        # [修改] 获取 mask
        explog_mask = input_data["explog_mask"].clone() if "explog_mask" in input_data else torch.ones(ground_truth_pos.shape[0], dtype=torch.bool, device=ground_truth_pos.device)

        ground_truth_pos.requires_grad_(True)
        ground_truth_vec.requires_grad_(True)

        src_point_embd = embd_all_verts[explog_src_idx]  # [N, EMBD_DIM]
        src_point_position = input_signal[explog_src_idx, :3]  # [N, 3]

        enhanced_condition = src_point_embd

        ground_truth_vec = remove_component_of_vector(ground_truth_vec, normal_all_verts[input_data["explog_src_idx"]])    # 这一行似乎没用……

        # ExpMap: vector --> position (Using manual High-Freq PE and inline logic)
        vec_encoded = self.mapping_PE(ground_truth_vec)
        pred_delta_pos = self.film_A(vec_encoded, enhanced_condition)
        pred_position = pred_delta_pos + src_point_position

        # LogMap: position --> vector
        rel_pos = ground_truth_pos - src_point_position
        pos_encoded = self.mapping_PE(rel_pos)
        pred_vector = self.film_B(pos_encoded, enhanced_condition)


        # region 计算损失函数

        def compute_combined_jacobian_loss_2(y_output, x_input, mask=None, conformal_lambda=1.0):
            """
            方案二：解耦的鲁棒等距 (Decoupled ARAP)

            特点：
            1. 既然 A 和 B 大多是等距的，我们直接约束 J^T J 接近 I。
            2. 关键在于【解耦】：分别计算 m11, m22, m33 与 1 的距离，而不是计算它们之间的方差。
            3. 这样允许某一维度的畸变不传递给其他维度。
            """

            def robust_loss(x, eps=1e-6):
                return torch.sqrt(x ** 2 + eps ** 2).mean()

            # --- 步骤 1: 计算梯度 (保持不变) ---
            grad_y1 = torch.autograd.grad(y_output[:, 0].sum(), x_input, create_graph=True, retain_graph=True)[0]
            grad_y2 = torch.autograd.grad(y_output[:, 1].sum(), x_input, create_graph=True, retain_graph=True)[0]
            grad_y3 = torch.autograd.grad(y_output[:, 2].sum(), x_input, create_graph=True, retain_graph=True)[0]

            # [修改] 如果提供了 mask，在这里应用 mask
            if mask is not None:
                grad_y1 = grad_y1[mask]
                grad_y2 = grad_y2[mask]
                grad_y3 = grad_y3[mask]

                # 如果 mask 后没有样本，直接返回 0 (防止 NaN)
                if grad_y1.shape[0] == 0:
                    return torch.tensor(0.0, device=grad_y1.device, requires_grad=True), torch.tensor(0.0, device=grad_y1.device, requires_grad=True)

            # --- 步骤 2: 计算度量张量 M ---
            J = torch.stack([grad_y1, grad_y2, grad_y3], dim=1)
            J_T = J.transpose(1, 2)
            M = torch.bmm(J_T, J)

            m11, m22, m33 = M[:, 0, 0], M[:, 1, 1], M[:, 2, 2]
            m12, m13, m23 = M[:, 0, 1], M[:, 0, 2], M[:, 1, 2]

            # --- 步骤 3: 独立的轴向伸缩惩罚 (Decoupled Scaling Loss) ---
            # 替代原有的 Eikonal Loss
            # 原有的 Eikonal 约束的是行向量 norm，这里直接约束 M 的对角线 (即缩放因子的平方)
            # 目标：m_ii -> 1.0
            loss_scaling_x = robust_loss(m11 - 1.0)
            loss_scaling_y = robust_loss(m22 - 1.0)
            loss_scaling_z = robust_loss(m33 - 1.0)

            total_scaling_loss = loss_scaling_x + loss_scaling_y + loss_scaling_z

            # --- 步骤 4: 正交约束 (Shear Loss) ---
            # 替代原有的 Conformal Loss 中的对角均等项
            # 我们只保留非对角项惩罚
            loss_shear = robust_loss(m12) + robust_loss(m13) + robust_loss(m23)

            # 这里的 conformal_lambda 可以理解为“保角性(正交性)相对于保距性(缩放)的权重”
            # 返回值映射：
            # loss_eikonal 位置 -> 返回 轴向伸缩误差 (Scaling)
            # loss_conformal 位置 -> 返回 剪切误差 (Shearing/Orthogonality)
            return total_scaling_loss, loss_shear * conformal_lambda


        # LogMap (loss_3): Apply mask
        loss_3_A, loss_4_A = compute_combined_jacobian_loss_2(pred_vector, ground_truth_pos, mask=explog_mask, conformal_lambda=1.0)
        # ExpMap (loss_4): No mask (use all data)
        loss_3_B, loss_4_B = compute_combined_jacobian_loss_2(pred_position, ground_truth_vec, mask=None, conformal_lambda=1.0)

        loss_3 = (loss_3_A + loss_3_B) / 2
        loss_4 = (loss_4_A + loss_4_B) / 2
        criterion = nn.L1Loss(reduction="none")
        loss_1 = criterion(pred_position, ground_truth_pos).mean()
        pred_vector_cycle = self.film_B(self.mapping_PE(pred_delta_pos), enhanced_condition)
        if explog_mask.any():
            loss_cycle = criterion(pred_vector_cycle, ground_truth_vec)[explog_mask].mean()
            loss_2 = criterion(pred_vector, ground_truth_vec)[explog_mask].mean()
        else:
            loss_cycle = pred_vector_cycle.sum() * 0
            loss_2 = pred_vector.sum() * 0

        ret_dict.update(loss_1=loss_1, loss_2=loss_2, loss_cycle=loss_cycle,
                        loss_3=loss_3, loss_4=loss_4)
        ret_dict["to_log_loss_names"] = list(ret_dict)
        ret_dict["loss_total"] = loss_1 + loss_2 + loss_cycle * 0.01 + loss_3 * 0.01 + loss_4 * 0.01
        return ret_dict

    def _step(self, batch, stage):
        with torch.enable_grad():
            result = self.make_prediction(batch)
        size = batch["octree"].batch_size
        for key in result["to_log_loss_names"]:
            self.log(f"{stage}/{key}", result[key], on_epoch=True, batch_size=size, sync_dist=True)
        self.log(f"{stage}/loss", result["loss_total"], on_epoch=True,
                 prog_bar=True, batch_size=size, sync_dist=True)
        return result["loss_total"]

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1., end_factor=0., total_iters=global_config.epochs)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
