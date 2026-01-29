import os
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.abstract_recommender import GeneralRecommender
from utils.utils import build_sim, build_knn_normalized_graph

def _cfg_safe(config, key, default):
    try:
        return config[key]
    except Exception:
        return default

class MTS4MM(GeneralRecommender):
    def __init__(self, config, dataset):
        super(MTS4MM, self).__init__(config, dataset)
        self.epoch = 0
        self.sparse = True
        self.n_ui_layers = config["n_ui_layers"]
        self.embedding_dim = config["embedding_size"]
        self.knn_k = config["knn_k"]
        self.n_layers = config["n_layers"]
        self.reg_weight = config["reg_weight"]
        self.cl_weight = float(_cfg_safe(config, "cl_loss", 0.0))
        self.use_kd = bool(_cfg_safe(config, "use_kd", True))
        self.ema_mu = float(_cfg_safe(config, "ema_mu", 0.995))
        self.kd_warmup_epochs = int(_cfg_safe(config, "kd_warmup_epochs", 5))
        self.kd_ramp_epochs = int(_cfg_safe(config, "kd_ramp_epochs", 10))
        self.kd_rank_weight = float(_cfg_safe(config, "kd_rank_weight", 0.05))
        self.kd_tau = float(_cfg_safe(config, "kd_tau", 1.0))
        self.kd_eps = float(_cfg_safe(config, "kd_eps", 1e-8))
        self.kd_emb_weight = float(_cfg_safe(config, "kd_emb_weight", 1e-4))
        self.kd_emb_on_users = bool(_cfg_safe(config, "kd_emb_on_users", False))
        self.tau_common = float(_cfg_safe(config, "tau_common", 1.5))
        self.freeze_feat_emb = bool(_cfg_safe(config, "freeze_feat_emb", False))
        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)
        self.norm_adj = self.get_adj_mat()
        self.R = self.sparse_mx_to_torch_sparse_tensor(self.R).float().to(self.device)
        self.norm_adj = self.sparse_mx_to_torch_sparse_tensor(self.norm_adj).float().to(self.device)
        dataset_path = os.path.abspath(config["data_path"] + config["dataset"])
        image_adj_file = os.path.join(dataset_path, f"image_adj_{self.knn_k}_{self.sparse}.pt")
        text_adj_file = os.path.join(dataset_path, f"text_adj_{self.knn_k}_{self.sparse}.pt")

        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(self.v_feat, freeze=self.freeze_feat_emb)
            if os.path.exists(image_adj_file):
                image_adj = torch.load(image_adj_file, map_location="cpu")
            else:
                image_adj = build_sim(self.image_embedding.weight.detach())
                image_adj = build_knn_normalized_graph(image_adj, topk=self.knn_k, is_sparse=self.sparse, norm_type="sym")
                torch.save(image_adj, image_adj_file)
            self.image_original_adj = image_adj.to(self.device)
            self.image_trs = nn.Linear(self.v_feat.shape[1], self.embedding_dim)
        else:
            self.image_embedding = None
            self.image_original_adj = None
            self.image_trs = None

        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(self.t_feat, freeze=self.freeze_feat_emb)
            if os.path.exists(text_adj_file):
                text_adj = torch.load(text_adj_file, map_location="cpu")
            else:
                text_adj = build_sim(self.text_embedding.weight.detach())
                text_adj = build_knn_normalized_graph(text_adj, topk=self.knn_k, is_sparse=self.sparse, norm_type="sym")
                torch.save(text_adj, text_adj_file)
            self.text_original_adj = text_adj.to(self.device)
            self.text_trs = nn.Linear(self.t_feat.shape[1], self.embedding_dim)
        else:
            self.text_embedding = None
            self.text_original_adj = None
            self.text_trs = None

        self.softmax = nn.Softmax(dim=-1)
        self.query_common = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, 1, bias=False),
        )
        self.gate_v = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        self.gate_t = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        self.gate_image_prefer = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        self.gate_text_prefer = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        self.t_user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.t_item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)

        if self.v_feat is not None:
            self.t_image_trs = nn.Linear(self.v_feat.shape[1], self.embedding_dim)
            self.t_gate_v = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        else:
            self.t_image_trs = None
            self.t_gate_v = None

        if self.t_feat is not None:
            self.t_text_trs = nn.Linear(self.t_feat.shape[1], self.embedding_dim)
            self.t_gate_t = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())
        else:
            self.t_text_trs = None
            self.t_gate_t = None

        self._init_teacher_from_student()
        self._set_teacher_requires_grad(False)

    def pre_epoch_processing(self):
        self.epoch += 1

    def get_adj_mat(self):
        adj_mat = sp.dok_matrix((self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32)
        adj_mat = adj_mat.tolil()
        R = self.interaction_matrix.tolil()
        adj_mat[: self.n_users, self.n_users :] = R
        adj_mat[self.n_users :, : self.n_users] = R.T
        adj_mat = adj_mat.todok()
        def normalized_adj_single(adj):
            rowsum = np.array(adj.sum(1))
            d_inv = np.power(rowsum, -0.5).flatten()
            d_inv[np.isinf(d_inv)] = 0.0
            d_mat_inv = sp.diags(d_inv)
            norm_adj = d_mat_inv.dot(adj_mat)
            norm_adj = norm_adj.dot(d_mat_inv)
            return norm_adj.tocoo()
        norm_adj_mat = normalized_adj_single(adj_mat)
        norm_adj_mat = norm_adj_mat.tolil()
        self.R = norm_adj_mat[: self.n_users, self.n_users :]
        return norm_adj_mat.tocsr()

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse.FloatTensor(indices, values, shape)

    @torch.no_grad()
    def _init_teacher_from_student(self):
        self.t_user_embedding.weight.data.copy_(self.user_embedding.weight.data)
        self.t_item_id_embedding.weight.data.copy_(self.item_id_embedding.weight.data)
        if self.v_feat is not None:
            self.t_image_trs.weight.data.copy_(self.image_trs.weight.data)
            self.t_image_trs.bias.data.copy_(self.image_trs.bias.data)
            self.t_gate_v[0].weight.data.copy_(self.gate_v[0].weight.data)
            self.t_gate_v[0].bias.data.copy_(self.gate_v[0].bias.data)
        if self.t_feat is not None:
            self.t_text_trs.weight.data.copy_(self.text_trs.weight.data)
            self.t_text_trs.bias.data.copy_(self.text_trs.bias.data)
            self.t_gate_t[0].weight.data.copy_(self.gate_t[0].weight.data)
            self.t_gate_t[0].bias.data.copy_(self.gate_t[0].bias.data)

    def _set_teacher_requires_grad(self, flag: bool):
        for p in self.t_user_embedding.parameters():
            p.requires_grad = flag
        for p in self.t_item_id_embedding.parameters():
            p.requires_grad = flag
        if self.t_image_trs is not None:
            for p in self.t_image_trs.parameters():
                p.requires_grad = flag
        if self.t_gate_v is not None:
            for p in self.t_gate_v.parameters():
                p.requires_grad = flag
        if self.t_text_trs is not None:
            for p in self.t_text_trs.parameters():
                p.requires_grad = flag
        if self.t_gate_t is not None:
            for p in self.t_gate_t.parameters():
                p.requires_grad = flag

    @torch.no_grad()
    def ema_update_teacher(self):
        mu = self.ema_mu
        self.t_user_embedding.weight.data.mul_(mu).add_(self.user_embedding.weight.data, alpha=(1.0 - mu))
        self.t_item_id_embedding.weight.data.mul_(mu).add_(self.item_id_embedding.weight.data, alpha=(1.0 - mu))
        if self.v_feat is not None:
            self.t_image_trs.weight.data.mul_(mu).add_(self.image_trs.weight.data, alpha=(1.0 - mu))
            self.t_image_trs.bias.data.mul_(mu).add_(self.image_trs.bias.data, alpha=(1.0 - mu))
            self.t_gate_v[0].weight.data.mul_(mu).add_(self.gate_v[0].weight.data, alpha=(1.0 - mu))
            self.t_gate_v[0].bias.data.mul_(mu).add_(self.gate_v[0].bias.data, alpha=(1.0 - mu))
        if self.t_feat is not None:
            self.t_text_trs.weight.data.mul_(mu).add_(self.text_trs.weight.data, alpha=(1.0 - mu))
            self.t_text_trs.bias.data.mul_(mu).add_(self.text_trs.bias.data, alpha=(1.0 - mu))
            self.t_gate_t[0].weight.data.mul_(mu).add_(self.gate_t[0].weight.data, alpha=(1.0 - mu))
            self.t_gate_t[0].bias.data.mul_(mu).add_(self.gate_t[0].bias.data, alpha=(1.0 - mu))

    def encode_ui_student(self, adj=None):
        if adj is None:
            adj = self.norm_adj
        ego_embeddings = torch.cat([self.user_embedding.weight, self.item_id_embedding.weight], dim=0)
        all_embeddings = [ego_embeddings]
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(adj, ego_embeddings)
            all_embeddings.append(ego_embeddings)
        return torch.stack(all_embeddings, dim=1).mean(dim=1)

    def encode_image_student(self):
        if self.v_feat is None:
            return None
        image_feats = self.image_trs(self.image_embedding.weight)
        image_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_v(image_feats))
        for _ in range(self.n_layers):
            if self.sparse:
                image_item_embeds = torch.sparse.mm(self.image_original_adj, image_item_embeds)
            else:
                image_item_embeds = torch.mm(self.image_original_adj, image_item_embeds)
        image_user_embeds = torch.sparse.mm(self.R, image_item_embeds)
        return torch.cat([image_user_embeds, image_item_embeds], dim=0)

    def encode_text_student(self):
        if self.t_feat is None:
            return None
        text_feats = self.text_trs(self.text_embedding.weight)
        text_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_t(text_feats))
        for _ in range(self.n_layers):
            if self.sparse:
                text_item_embeds = torch.sparse.mm(self.text_original_adj, text_item_embeds)
            else:
                text_item_embeds = torch.mm(self.text_original_adj, text_item_embeds)
        text_user_embeds = torch.sparse.mm(self.R, text_item_embeds)
        return torch.cat([text_user_embeds, text_item_embeds], dim=0)

    def fuse_student(self, content_embeds, image_embeds, text_embeds):
        if image_embeds is None and text_embeds is None:
            return content_embeds + content_embeds, content_embeds
        if image_embeds is None:
            common_embeds = text_embeds
            sep_image_embeds, sep_text_embeds = 0.0, 0.0
        elif text_embeds is None:
            common_embeds = image_embeds
            sep_image_embeds, sep_text_embeds = 0.0, 0.0
        else:
            att_common = torch.cat([self.query_common(image_embeds), self.query_common(text_embeds)], dim=-1)
            weight_common = self.softmax(att_common / max(self.tau_common, 1e-6))
            common_embeds = (weight_common[:, 0].unsqueeze(1) * image_embeds + weight_common[:, 1].unsqueeze(1) * text_embeds)
            sep_image_embeds = image_embeds - common_embeds
            sep_text_embeds = text_embeds - common_embeds

        image_prefer = self.gate_image_prefer(content_embeds)
        text_prefer = self.gate_text_prefer(content_embeds)
        if isinstance(sep_image_embeds, torch.Tensor):
            sep_image_embeds = torch.multiply(image_prefer, sep_image_embeds)
        if isinstance(sep_text_embeds, torch.Tensor):
            sep_text_embeds = torch.multiply(text_prefer, sep_text_embeds)

        if image_embeds is None:
            side_embeds = (sep_text_embeds + common_embeds) / 2
        elif text_embeds is None:
            side_embeds = (sep_image_embeds + common_embeds) / 2
        else:
            side_embeds = (sep_image_embeds + sep_text_embeds + common_embeds) / 3
        return content_embeds + side_embeds, side_embeds

    @torch.no_grad()
    def encode_ui_teacher(self, adj=None):
        if adj is None:
            adj = self.norm_adj
        ego_embeddings = torch.cat([self.t_user_embedding.weight, self.t_item_id_embedding.weight], dim=0)
        all_embeddings = [ego_embeddings]
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(adj, ego_embeddings)
            all_embeddings.append(ego_embeddings)
        return torch.stack(all_embeddings, dim=1).mean(dim=1)

    @torch.no_grad()
    def encode_image_teacher(self):
        if self.v_feat is None:
            return None
        image_feats = self.t_image_trs(self.image_embedding.weight.detach())
        image_item_embeds = torch.multiply(self.t_item_id_embedding.weight, self.t_gate_v(image_feats))
        for _ in range(self.n_layers):
            if self.sparse:
                image_item_embeds = torch.sparse.mm(self.image_original_adj, image_item_embeds)
            else:
                image_item_embeds = torch.mm(self.image_original_adj, image_item_embeds)
        image_user_embeds = torch.sparse.mm(self.R, image_item_embeds)
        return torch.cat([image_user_embeds, image_item_embeds], dim=0)

    @torch.no_grad()
    def encode_text_teacher(self):
        if self.t_feat is None:
            return None
        text_feats = self.t_text_trs(self.text_embedding.weight.detach())
        text_item_embeds = torch.multiply(self.t_item_id_embedding.weight, self.t_gate_t(text_feats))
        for _ in range(self.n_layers):
            if self.sparse:
                text_item_embeds = torch.sparse.mm(self.text_original_adj, text_item_embeds)
            else:
                text_item_embeds = torch.mm(self.text_original_adj, text_item_embeds)
        text_user_embeds = torch.sparse.mm(self.R, text_item_embeds)
        return torch.cat([text_user_embeds, text_item_embeds], dim=0)

    def forward(self, adj, train=False, return_views=False):
        content_embeds = self.encode_ui_student(adj)
        image_embeds = self.encode_image_student()
        text_embeds = self.encode_text_student()
        all_embeds, side_embeds = self.fuse_student(content_embeds, image_embeds, text_embeds)
        all_users, all_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)
        if not train and not return_views:
            return all_users, all_items
        if return_views:
            return (all_users, all_items, side_embeds, content_embeds, image_embeds, text_embeds)
        return all_users, all_items, side_embeds, content_embeds

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(users * pos_items, dim=1)
        neg_scores = torch.sum(users * neg_items, dim=1)
        regularizer = (0.5 * (users**2).sum() + 0.5 * (pos_items**2).sum() + 0.5 * (neg_items**2).sum()) / self.batch_size
        mf_loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        emb_loss = self.reg_weight * regularizer
        return mf_loss, emb_loss, 0.0

    def InfoNCE(self, view1, view2, temperature):
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
        pos_score = torch.exp(((view1 * view2).sum(dim=-1)) / temperature)
        ttl_score = torch.exp(torch.matmul(view1, view2.transpose(0, 1)) / temperature).sum(dim=1)
        return -torch.log(pos_score / (ttl_score + 1e-12)).mean()

    def _kd_scale(self):
        if self.epoch <= self.kd_warmup_epochs:
            return 0.0
        t = (self.epoch - self.kd_warmup_epochs) / max(1, self.kd_ramp_epochs)
        return float(min(1.0, max(0.0, t)))

    @torch.no_grad()
    def _compute_teacher_views(self):
        return {"ui": self.encode_ui_teacher(self.norm_adj), "img": self.encode_image_teacher(), "txt": self.encode_text_teacher()}

    def _rank_kd_loss_logits(self, users, candidates, stu_user_e, stu_item_e, t_views):
        tau = max(self.kd_tau, 10)
        log_p_s = F.log_softmax(torch.matmul(stu_user_e, stu_item_e.transpose(0, 1)) / tau, dim=1)
        t_logits_list = []
        for name in ["ui", "img", "txt"]:
            t_embeds = t_views.get(name)
            if t_embeds is not None:
                u_t, i_t = torch.split(t_embeds, [self.n_users, self.n_items], dim=0)
                t_logits_list.append(torch.matmul(u_t[users], i_t[candidates].transpose(0, 1)))
        if not t_logits_list:
            return 0.0
        all_t_logits = torch.stack(t_logits_list, dim=0)
        confidence = torch.max(all_t_logits, dim=-1)[0]
        t_weights = F.softmax(confidence / tau, dim=0).unsqueeze(-1)
        t_probs = F.softmax(all_t_logits / tau, dim=-1)
        p_t_combined = torch.sum(t_probs * t_weights, dim=0)
        return F.kl_div(log_p_s, p_t_combined, reduction="batchmean") * (tau**2)

    def _cal_teacher_rec_loss(self, users, pos, negs, t_views):
        t_logits_list = []
        for name in ["ui", "img", "txt"]:
            t_embeds = t_views.get(name)
            if t_embeds is not None:
                u_t, i_t = torch.split(t_embeds, [self.n_users, self.n_items], dim=0)
                scores, _, _ = self.bpr_loss(u_t[users], i_t[pos], i_t[negs])
                t_logits_list.append(scores)
        return torch.mean(torch.stack(t_logits_list, dim=0))

    def _emb_kd_loss(self, candidates, stu_views, t_views):
        def mse_norm(a, b):
            return F.mse_loss(F.normalize(a, dim=-1), F.normalize(b, dim=-1))
        loss = 0.0
        for name in ["ui", "img", "txt"]:
            s_v, t_v = stu_views.get(name), t_views.get(name)
            if s_v is not None and t_v is not None:
                _, s_i = torch.split(s_v, [self.n_users, self.n_items], dim=0)
                _, t_i = torch.split(t_v, [self.n_users, self.n_items], dim=0)
                loss += mse_norm(s_i[candidates], t_i[candidates])
        return loss

    def calculate_loss(self, interaction):
        users, pos_items, neg_items = interaction[0], interaction[1], interaction[2]
        ua_e, ia_e, side_embeds, content_embeds, image_embeds, text_embeds = self.forward(self.norm_adj, train=True, return_views=True)
        mf_loss, emb_loss, reg_loss = self.bpr_loss(ua_e[users], ia_e[pos_items], ia_e[neg_items])
        side_u, side_i = torch.split(side_embeds, [self.n_users, self.n_items], dim=0)
        cont_u, cont_i = torch.split(content_embeds, [self.n_users, self.n_items], dim=0)
        cl_loss = self.cl_weight * (self.InfoNCE(side_i[pos_items], cont_i[pos_items], 0.2) + self.InfoNCE(side_u[users], cont_u[users], 0.2))
        total = mf_loss + emb_loss + reg_loss + cl_loss
        kd_scale = self._kd_scale()
        kd_rankloss, kd_embloss = torch.zeros_like(total), torch.zeros_like(total)
        t_views = self._compute_teacher_views()
        t_rec = self._cal_teacher_rec_loss(users, pos_items, neg_items, t_views)
        if self.use_kd and kd_scale > 0.0:
            candidates = torch.unique(torch.cat([pos_items, neg_items], dim=0))
            if self.kd_rank_weight > 0:
                kd_rankloss = kd_scale * self.kd_rank_weight * self._rank_kd_loss_logits(users, candidates, ua_e[users], ia_e[candidates], t_views)
            if self.kd_emb_weight > 0:
                kd_embloss = kd_scale * self.kd_emb_weight * self._emb_kd_loss(candidates, {"ui": content_embeds, "img": image_embeds, "txt": text_embeds}, t_views)
        return total, t_rec, kd_rankloss, kd_embloss

    def full_sort_predict(self, interaction):
        user = interaction[0]
        restore_user_e, restore_item_e = self.forward(self.norm_adj)
        return torch.matmul(restore_user_e[user], restore_item_e.transpose(0, 1))

    def post_optimizer_step(self):
        if self.use_kd:
            self.ema_update_teacher()