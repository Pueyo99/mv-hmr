import glob
import os
from pathlib import Path

import numpy as np
import torch
import trimesh

from pytorch_sdf import sdf as _sdf_module


_FACE_IDX_PATH = Path(__file__).parent.parent.parent / "utils/files/smplx_simplified_face_idx.npy"

CACHE: dict = {}  # keyed by (face_idx_path_str, valid_vertices_idx is not None)


# ---------------------------------------------------------------------------
# Bounding-box helpers
# ---------------------------------------------------------------------------

def _get_3d_bbox(vertices: torch.Tensor) -> torch.Tensor:
    """(B, V, 3) -> (B, 2, 3) axis-aligned bounding box."""
    return torch.stack([vertices.min(dim=1)[0], vertices.max(dim=1)[0]], dim=1)


def _get_iou(bbox1: torch.Tensor, bbox2: torch.Tensor) -> torch.Tensor:
    """Volumetric IoU between two (B, 2, 3) bounding-box tensors."""
    intersection = torch.max(
        torch.min(bbox1[:, 1], bbox2[:, 1]) - torch.max(bbox1[:, 0], bbox2[:, 0]),
        torch.zeros_like(bbox1[:, 0]),
    )
    union = torch.max(bbox1[:, 1], bbox2[:, 1]) - torch.min(bbox1[:, 0], bbox2[:, 0])
    return torch.prod(intersection, dim=1) / torch.prod(union, dim=1).clamp(min=1e-9)


# ---------------------------------------------------------------------------
# MultiSDF
# ---------------------------------------------------------------------------

class MultiSDF:
    """SDF-based interpenetration losses for SMPL-X bodies.

    Args:
        face_idx_path: path to .npy file with (F, 3) int32 face array for the
            simplified mesh.
        part_mesh_path: directory of per-body-part .ply files (required only by
            batch_multi_sdf_loss; leave None to skip self-intersection).
        max_batch_size: max time-steps per SDF call.
        valid_vertices_idx: index array selecting which vertices to test for
            inter-body penetration; None = all vertices.
        distance_method: BVH backend passed to pytorch_sdf (default "bvh").
    """

    def __init__(
        self,
        face_idx_path: str,
        part_mesh_path: str | None = None,
        max_batch_size: int = 50,
        valid_vertices_idx=None,
        distance_method: str = "bvh",
    ):
        self.mesh_faces = np.load(face_idx_path).astype(np.int32)
        self.part_mesh_path = glob.glob(f"{part_mesh_path}/*.ply") if part_mesh_path else []
        self.max_batch_size = max_batch_size
        self.valid_vertices_idx = (
            valid_vertices_idx.astype(bool) if valid_vertices_idx is not None else None
        )
        self.distance_method = distance_method
        self.sdf = _sdf_module.SDF(distance_method=distance_method).sdf_with_winding_numbers

        self.fixed_mesh = None
        self.part_meshes = None
        self.total_sdf = None
        self.source_mesh = None
        self.face_masks: dict = {}
        self.sdf_part_params: dict = {}

    # ------------------------------------------------------------------
    # Loss 1 — inter-body repulsion / contact
    # ------------------------------------------------------------------

    def multi_people_sdf_loss(
        self,
        bodies_vertices: list[torch.Tensor],
        ignore_fist_t_frames: int = 10,
        weight: float = 1.0,
    ) -> torch.Tensor:
        """Penalise mutual body penetration across a list of bodies.

        Args:
            bodies_vertices: list of (T, V, 3) tensors, one per person.
            ignore_fist_t_frames: skip the first N frames (warmup).
            weight: scalar loss weight.
        Returns:
            Scalar loss tensor.
        """
        total_loss = torch.tensor(0.0, device=bodies_vertices[0].device)

        for main_body_id, body_vertices in enumerate(bodies_vertices):
            bbox_fixed = _get_3d_bbox(body_vertices)
            body_triangles = body_vertices[:, self.mesh_faces].detach()

            for body_id, body_vertices_other in enumerate(bodies_vertices):
                if body_id == main_body_id:
                    continue

                iou = _get_iou(bbox_fixed, _get_3d_bbox(body_vertices_other))
                valid_iou = iou > 0.1
                valid_iou[:ignore_fist_t_frames] = False
                if not valid_iou.any().item():
                    continue

                body_triangles_new = body_triangles[valid_iou].contiguous()
                if self.valid_vertices_idx is not None:
                    query_verts = body_vertices_other[valid_iou][:, self.valid_vertices_idx].contiguous()
                else:
                    query_verts = body_vertices_other[valid_iou].contiguous()

                total_frames = body_triangles_new.shape[0]
                bs = min(self.max_batch_size, total_frames)
                starts = list(range(0, total_frames, bs))
                ends = starts[1:] + [total_frames]

                for s, e in zip(starts, ends):
                    min_dist, inside = self.sdf(
                        query_verts[s:e].contiguous(),
                        body_triangles_new[s:e].contiguous(),
                        None,
                    )
                    if inside.any().item():
                        total_loss = total_loss + torch.relu(-0.002 - min_dist[inside]).pow(2).mean()

        return weight * total_loss

    def mean_penetration_depth(
        self,
        bodies_vertices: list[torch.Tensor],
    ) -> tuple[torch.Tensor, int]:
        """Mean depth of penetrating vertices across all ordered person pairs and frames.

        Args:
            bodies_vertices: list of (T, V, 3) tensors, one per person.
        Returns:
            (total_depth, n_inside): sum of penetration depths (meters) and vertex count.
        """
        device = bodies_vertices[0].device
        total_depth = torch.tensor(0.0, device=device)
        n_inside = 0

        for main_id, body_main in enumerate(bodies_vertices):
            bbox_main = _get_3d_bbox(body_main)
            body_triangles = body_main[:, self.mesh_faces].detach()

            for other_id, body_other in enumerate(bodies_vertices):
                if other_id == main_id:
                    continue

                iou = _get_iou(bbox_main, _get_3d_bbox(body_other))
                valid_iou = iou > 0.1
                if not valid_iou.any().item():
                    continue

                body_triangles_new = body_triangles[valid_iou].contiguous()
                if self.valid_vertices_idx is not None:
                    query_verts = body_other[valid_iou][:, self.valid_vertices_idx].contiguous()
                else:
                    query_verts = body_other[valid_iou].contiguous()

                total_frames = body_triangles_new.shape[0]
                bs = min(self.max_batch_size, total_frames)
                starts = list(range(0, total_frames, bs))
                ends = starts[1:] + [total_frames]

                for s, e in zip(starts, ends):
                    min_dist, inside = self.sdf(
                        query_verts[s:e].contiguous(),
                        body_triangles_new[s:e].contiguous(),
                        None,
                    )
                    if inside.any().item():
                        total_depth = total_depth + (-min_dist[inside]).sum()
                        n_inside += int(inside.sum().item())

        return total_depth, n_inside

    # ------------------------------------------------------------------
    # Loss 2 — intra-body self-intersection (requires .ply part files)
    # ------------------------------------------------------------------

    def _segment_mesh_into_parts(self, source_mesh: trimesh.Trimesh):
        self.part_meshes = {}
        for path in self.part_mesh_path:
            name = os.path.basename(path).split(".")[0]
            full = source_mesh.copy()
            if name not in self.face_masks:
                mesh = trimesh.load_mesh(path)
                self.face_masks[name] = np.array(mesh.visual.face_colors[:, 0] == 255, dtype=bool)
            full.update_faces(self.face_masks[name])
            full.remove_unreferenced_vertices()
            self.part_meshes[name] = full

    def _segment_mesh_batch(self, source_verts_np: np.ndarray):
        vertices: dict[str, list] = {}
        faces: dict[str, list] = {}
        for verts in source_verts_np:
            mesh = trimesh.Trimesh(verts, self.mesh_faces)
            for path in self.part_mesh_path:
                name = os.path.basename(path).split(".")[0]
                m = mesh.copy()
                m.update_faces(self.face_masks[name])
                m.remove_unreferenced_vertices()
                vertices.setdefault(name, []).append(m.vertices)
                faces.setdefault(name, []).append(m.vertices[m.faces])
        return (
            {k: np.asarray(v) for k, v in vertices.items()},
            {k: np.asarray(v) for k, v in faces.items()},
        )

    def batch_multi_sdf_loss(self, source_verts_batch: torch.Tensor, weight: float = 1.0) -> torch.Tensor:
        """Penalise self-intersections within a single body over a time sequence.

        Args:
            source_verts_batch: (T, V, 3) tensor of simplified-mesh vertices.
            weight: scalar loss weight.
        Returns:
            Scalar loss tensor. Returns zero if no part_mesh_path was configured.
        """
        total_loss = torch.tensor(0.0, device=source_verts_batch.device, requires_grad=True)
        if not self.part_mesh_path:
            return total_loss

        verts_np = source_verts_batch.detach().cpu().numpy()
        if self.source_mesh is None:
            self.source_mesh = trimesh.Trimesh(verts_np[-1], self.mesh_faces)
        else:
            self.source_mesh.vertices = verts_np[-1]
        self._segment_mesh_into_parts(self.source_mesh)
        part_verts, part_triangles = self._segment_mesh_batch(verts_np)

        T = source_verts_batch.shape[0]
        bs = min(self.max_batch_size, T)
        starts = list(range(0, T, bs))
        ends = starts[1:] + [T]

        for name in part_verts:
            triangles = torch.from_numpy(part_triangles[name]).float().to(source_verts_batch.device)
            for s, e in zip(starts, ends):
                pts = source_verts_batch[s:e].contiguous()
                with torch.no_grad():
                    tris = triangles[s:e]
                min_dist, inside = self.sdf(pts, tris, None)
                total_loss = total_loss + (-min_dist[inside]).sum()

        return weight * total_loss


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_multisdf(face_idx_path=None, valid_vertices_idx=None) -> MultiSDF:
    """Return a cached MultiSDF for the given face file and optional query mask."""
    face_idx_path = face_idx_path or _FACE_IDX_PATH
    key = (str(face_idx_path), valid_vertices_idx is not None)
    if key not in CACHE:
        CACHE[key] = MultiSDF(face_idx_path=str(face_idx_path), max_batch_size=8,
                              valid_vertices_idx=valid_vertices_idx)
    return CACHE[key]


def interpenetration_metric(
    verts: torch.Tensor,
    scene_ptr=None,
    face_idx_path=None,
) -> tuple[torch.Tensor, int]:
    """Mean penetration depth across multi-person scenes, for evaluation.

    Args:
        verts:         (P, L, V, 3) SMPL-X vertices in world space.
        scene_ptr:     1-D int tensor (n_scenes+1); None = all P in one scene.
        face_idx_path: path to .npy face index file; None = default simplified mesh.
    Returns:
        (total_depth, n_mp_sequences):
            total_depth:    sum of per-sequence mean penetration depths (meters).
            n_mp_sequences: number of multi-person sequences processed.
    """
    P = verts.shape[0]
    if scene_ptr is None:
        scene_ptr = torch.tensor([0, P], device=verts.device)
    msdf = get_multisdf(face_idx_path)
    total_depth = verts.new_zeros(1).squeeze()
    n_mp = 0
    for i in range(len(scene_ptr) - 1):
        s, e = int(scene_ptr[i]), int(scene_ptr[i + 1])
        if e - s < 2:
            continue
        n_mp += 1
        bodies = [verts[p] for p in range(s, e)]
        depth, n_inside = msdf.mean_penetration_depth(bodies)
        # normalise per sequence: mean depth over all penetrating vertices
        total_depth = total_depth + (depth / max(n_inside, 1))
    return total_depth, n_mp


def interpenetration_loss(
    verts: torch.Tensor,
    scene_ptr=None,
    face_idx_path=None,
    valid_vertices_idx=None,
) -> torch.Tensor:
    """SDF inter-person interpenetration loss, applied only within each scene.

    Args:
        verts:             (P, L, V, 3) SMPL-X vertices in world space.
        scene_ptr:         1-D int tensor (n_scenes+1); None = all P in one scene.
        face_idx_path:     path to .npy face index file; None = default simplified mesh.
        valid_vertices_idx: optional bool mask (V,) to filter query vertices.
    Returns:
        Scalar loss (zero when every scene has fewer than 2 people).
    """
    P = verts.shape[0]
    if scene_ptr is None:
        scene_ptr = torch.tensor([0, P], device=verts.device)
    msdf = get_multisdf(face_idx_path, valid_vertices_idx)
    loss = verts.new_zeros(1).squeeze()
    for i in range(len(scene_ptr) - 1):
        s, e = int(scene_ptr[i]), int(scene_ptr[i + 1])
        if e - s < 2:
            continue
        bodies = [verts[p] for p in range(s, e)]
        loss = loss + msdf.multi_people_sdf_loss(bodies)
    return loss
