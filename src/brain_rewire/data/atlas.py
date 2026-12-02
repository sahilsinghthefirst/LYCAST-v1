from __future__ import annotations

import gzip
import struct
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


CAST_SUBJECTS: tuple[str, ...] = ("sub-cast1", "sub-cast2", "sub-cast3")
MSC_ALL_SUBJECTS: tuple[str, ...] = tuple(f"sub-MSC{i:02d}" for i in range(1, 11))

MSC_EXCLUDED_OVERLAP_SUBJECTS: dict[str, str] = {
    "sub-MSC02": "sub-cast1",
    "sub-MSC06": "sub-cast2",
}
MSC_FALSE_ALARM_CONTROL_SUBJECTS: tuple[str, ...] = tuple(
    s for s in MSC_ALL_SUBJECTS if s not in MSC_EXCLUDED_OVERLAP_SUBJECTS
)


class SubjectLeakageError(ValueError):
    pass


def assert_no_leaked_subject(sid: str) -> None:
    if sid in MSC_EXCLUDED_OVERLAP_SUBJECTS:
        raise SubjectLeakageError(
            f"Patch 3 leakage guard triggered: {sid} (== {MSC_EXCLUDED_OVERLAP_SUBJECTS[sid]}) "
            "is strictly prohibited."
        )


def validate_msc_false_alarm_cohort(subjects: Iterable[str]) -> tuple[str, ...]:
    subject_list = tuple(subjects)
    leaked = [s for s in subject_list if s in MSC_EXCLUDED_OVERLAP_SUBJECTS]
    if leaked:
        details = ", ".join(f"{s} (== {MSC_EXCLUDED_OVERLAP_SUBJECTS[s]})" for s in leaked)
        raise SubjectLeakageError(
            f"Patch 3 violation: overlapping ds002766 cast subject(s) found in MSC "
            f"false-alarm control cohort: {details}. Exclude sub-MSC02 and sub-MSC06."
        )
    unknown = [s for s in subject_list if s not in MSC_ALL_SUBJECTS]
    if unknown:
        raise ValueError(f"Unknown MSC subject ID(s): {unknown}")
    if len(set(subject_list)) != len(subject_list):
        raise ValueError(f"Duplicate MSC subject ID(s) in cohort: {subject_list}")
    expected = set(MSC_FALSE_ALARM_CONTROL_SUBJECTS)
    if set(subject_list) != expected:
        missing = sorted(expected - set(subject_list))
        raise ValueError(
            f"MSC false-alarm control must contain all 8 non-overlapping subjects; missing: {missing}"
        )
    return subject_list


def get_msc_false_alarm_subjects() -> tuple[str, ...]:
    return validate_msc_false_alarm_cohort(MSC_FALSE_ALARM_CONTROL_SUBJECTS)


V4_CORE_5_RULES: tuple[str, ...] = ("product", "receiving", "sending", "global", "local_gain")


def assert_v4_full_rank_rules(weights: Mapping[str, float]) -> None:
    if "average" in weights and abs(float(weights["average"])) > 0.0:
        raise ValueError(
            "V4 Invariant 2 violation: exact algebraic duplicate `average` is forbidden. "
            f"Use full-rank 5-rule basis: {V4_CORE_5_RULES}"
        )
    unknown = set(weights.keys()) - set(V4_CORE_5_RULES) - {"average"}
    if unknown:
        raise ValueError(f"Unknown plasticity rule(s): {sorted(unknown)}")


CAST_MAIN_TR_SEC: dict[str, float] = {"sub-cast1": 2.2, "sub-cast2": 1.1, "sub-cast3": 1.1}
MSC_TR_SEC: float = 2.2
DS007022_TR_SEC: float = 1.41
DS007022_SESSION_DAYS: dict[str, float] = {
    "ses-pre": -7.0,
    "ses-0": 0.0,
    "ses-1": 7.0,
    "ses-2": 42.0,
    "ses-3": 91.0,
    "ses-4": 182.0,
    "ses-5": 257.0,
}
DS006693_TR_SEC: float = 1.5
DS005598_TR_SEC: float = 2.0
DS008064_TR_SEC: float = 3.0
DS001927_TR_SEC: float = 1.25
DS000201_TR_SEC: float = 2.5
DS004101_TR_SEC: float = 2.4
DS003037_TR_SEC: float = 2.0
DS001408_TR_SEC: float = 2.0
DS004021_TR_SEC: float = 2.0

SCHAEFER200_LH_SOMMOT: tuple[int, ...] = tuple(range(14, 30))
SCHAEFER200_RH_SOMMOT: tuple[int, ...] = tuple(range(115, 134))
SCHAEFER200_BILATERAL_SOMMOT: tuple[int, ...] = SCHAEFER200_LH_SOMMOT + SCHAEFER200_RH_SOMMOT

DS006693_MNI_TARGETS: dict[str, dict[str, Any]] = {
    "aOFC": {
        "tms_mni": (44.0, 28.0, 38.0),
        "network_seed_mni": (34.0, 54.0, -14.0),
        "tms_radius_mm": 15.0,
        "network_radius_mm": 20.0,
    },
    "pOFC": {
        "tms_mni": (46.0, 38.0, 14.0),
        "network_seed_mni": (28.0, 38.0, -16.0),
        "tms_radius_mm": 15.0,
        "network_radius_mm": 20.0,
    },
}

DS001927_MNI_TARGETS: dict[str, dict[str, Any]] = {
    "fro": {"mni": (-48.0, 43.0, 35.0), "radius_mm": 18.0, "label": "LH_DLPFC_1Hz_rTMS"},
    "occ": {"mni": (-14.0, -96.0, -6.0), "radius_mm": 18.0, "label": "LH_Occipital_1Hz_rTMS"},
    "ctr": {"mni": (-58.0, -56.0, 14.0), "radius_mm": 18.0, "label": "LH_TPJ_1Hz_rTMS"},
}
DS008064_DLPFC_MNI: tuple[float, float, float] = (-44.0, 40.0, 29.0)
DS004101_T4P4_MNI: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (62.0, -24.0, -10.0),
    (42.0, -64.0, 46.0),
)
DS003037_DLPFC_MNI: tuple[float, float, float] = (-38.0, 44.0, 26.0)
DS003037_TARGET_RADIUS_MM: float = 20.0
DS001408_T4P4_MNI: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (62.0, -24.0, -10.0),
    (42.0, -64.0, 46.0),
)
DS001408_TARGET_RADIUS_MM: float = 18.0
DS004021_VISUOMOTOR_SEEDS_MNI: dict[str, tuple[tuple[float, float, float], float]] = {
    "LH_SM1_hand": ((-38.0, -22.0, 56.0), 18.0),
    "LH_PMd": ((-26.0, -8.0, 58.0), 16.0),
    "LH_SPL_PPC": ((-28.0, -58.0, 56.0), 16.0),
    "RH_SPL_PPC": ((28.0, -58.0, 56.0), 16.0),
}


_NIFTI1_DTYPE_MAP: dict[int, Any] = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


@dataclass
class Nifti1Volume:
    data: np.ndarray
    affine: np.ndarray
    pixdim: tuple[float, float, float, float]
    tr_sec: float


def _qform_to_affine(raw: bytes, endian: str) -> np.ndarray:
    pixdim = struct.unpack(f"{endian}8f", raw[76:108])
    qb, qc, qd, qx, qy, qz = struct.unpack(f"{endian}6f", raw[256:280])
    qa = float(np.sqrt(max(0.0, 1.0 - (qb * qb + qc * qc + qd * qd))))
    qfac = -1.0 if pixdim[0] < 0.0 else 1.0
    R = np.array(
        [
            [qa * qa + qb * qb - qc * qc - qd * qd, 2 * (qb * qc - qa * qd), 2 * (qb * qd + qa * qc)],
            [2 * (qb * qc + qa * qd), qa * qa + qc * qc - qb * qb - qd * qd, 2 * (qc * qd - qa * qb)],
            [2 * (qb * qd - qa * qc), 2 * (qc * qd + qa * qb), qa * qa + qd * qd - qb * qb - qc * qc],
        ],
        dtype=np.float64,
    )
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = R * np.array([pixdim[1], pixdim[2], pixdim[3] * qfac], dtype=np.float64)[None, :]
    aff[:3, 3] = [qx, qy, qz]
    return aff


def load_nifti1_file(path: str | Path) -> Nifti1Volume:
    p = Path(path)
    raw_bytes = p.read_bytes()
    is_gz = len(raw_bytes) >= 2 and raw_bytes[:2] == b"\x1f\x8b"
    raw = gzip.decompress(raw_bytes) if is_gz else raw_bytes
    if len(raw) < 348:
        raise ValueError(f"Buffer too small ({len(raw)} bytes) for NIfTI-1 header.")

    sizeof_hdr = struct.unpack("<i", raw[:4])[0]
    endian = "<"
    if sizeof_hdr != 348:
        if struct.unpack(">i", raw[:4])[0] == 348:
            endian = ">"
        else:
            raise ValueError(f"Invalid NIfTI-1 sizeof_hdr={sizeof_hdr}")

    dims = struct.unpack(f"{endian}8h", raw[40:56])
    ndim = int(dims[0])
    shape = tuple(int(dims[i]) for i in range(1, ndim + 1))
    datatype = struct.unpack(f"{endian}h", raw[70:72])[0]
    pixdim = struct.unpack(f"{endian}8f", raw[76:108])
    vox_offset = int(struct.unpack(f"{endian}f", raw[108:112])[0])
    scl_slope, scl_inter = struct.unpack(f"{endian}ff", raw[112:120])
    sform_code = struct.unpack(f"{endian}h", raw[254:256])[0]

    if sform_code > 0:
        r0 = struct.unpack(f"{endian}4f", raw[280:296])
        r1 = struct.unpack(f"{endian}4f", raw[296:312])
        r2 = struct.unpack(f"{endian}4f", raw[312:328])
        affine = np.array([r0, r1, r2, (0.0, 0.0, 0.0, 1.0)], dtype=np.float64)
    else:
        affine = _qform_to_affine(raw, endian)

    dtype = np.dtype(_NIFTI1_DTYPE_MAP[datatype]).newbyteorder(endian)
    arr = np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)), offset=vox_offset).reshape(shape, order="F")
    arr_f32 = arr.astype(np.float32, copy=True)
    if np.isfinite(scl_slope) and scl_slope not in (0.0, 1.0):
        arr_f32 *= np.float32(scl_slope)
    if np.isfinite(scl_inter) and scl_inter != 0.0:
        arr_f32 += np.float32(scl_inter)
    tr_sec = float(pixdim[4]) if ndim >= 4 and pixdim[4] > 0 else 0.0
    return Nifti1Volume(
        data=arr_f32,
        affine=affine,
        pixdim=(float(pixdim[1]), float(pixdim[2]), float(pixdim[3]), tr_sec),
        tr_sec=tr_sec,
    )


def load_schaefer_parcel_names(dlabel_path: str | Path) -> list[str]:
    raw = Path(dlabel_path).read_bytes()
    if len(raw) < 552 or struct.unpack("<i", raw[:4])[0] != 540:
        raise ValueError(f"Invalid NIfTI-2/CIFTI-2 file: {dlabel_path}")
    esize, ecode = struct.unpack("<ii", raw[544:552])
    if ecode != 32:
        raise ValueError(f"Expected CIFTI XML extension ecode=32, got {ecode}")
    xml_raw = raw[552 : 552 + esize].rstrip(b"\x00")
    end_idx = xml_raw.find(b"</CIFTI>")
    root = ET.fromstring(xml_raw[: end_idx + len(b"</CIFTI>")])
    label_map: dict[int, str] = {}
    for lb in root.iter("Label"):
        key = int(lb.attrib["Key"])
        if key > 0 and lb.text:
            label_map[key] = lb.text.strip()
    n_cort = max(label_map.keys())
    return [label_map.get(k, f"Parcel_{k}") for k in range(1, n_cort + 1)]


class VolumetricSchaefer200Atlas:

    def __init__(
        self,
        nii_path: str | Path = "data/atlases/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
        dlabel_path: str | Path = "data/atlases/Schaefer2018_200Parcels_7Networks_order.dlabel.nii",
    ) -> None:
        vol = load_nifti1_file(nii_path)
        self.labels_3d = np.rint(vol.data).astype(np.int32)
        self.affine = vol.affine
        self.inv_affine = np.linalg.inv(vol.affine)
        self.n_parcels = 200
        if Path(dlabel_path).exists():
            self.parcel_names = load_schaefer_parcel_names(dlabel_path)
        else:
            self.parcel_names = [f"Schaefer200_Parcel_{k}" for k in range(1, 201)]

        self.centroids_mni = np.zeros((self.n_parcels, 3), dtype=np.float64)
        for pid in range(1, self.n_parcels + 1):
            ijk = np.argwhere(self.labels_3d == pid)
            if len(ijk) > 0:
                mean_ijk = ijk.mean(axis=0)
                self.centroids_mni[pid - 1] = (self.affine[:3, :3] @ mean_ijk) + self.affine[:3, 3]

    def map_mni_coord_to_parcel(
        self, mni_xyz: tuple[float, float, float] | np.ndarray
    ) -> tuple[int, str, float]:
        xyz = np.asarray(mni_xyz, dtype=np.float64).reshape(3)
        ijk = np.rint((self.inv_affine[:3, :3] @ xyz) + self.inv_affine[:3, 3]).astype(int)
        sx, sy, sz = self.labels_3d.shape
        if 0 <= ijk[0] < sx and 0 <= ijk[1] < sy and 0 <= ijk[2] < sz:
            lbl = int(self.labels_3d[ijk[0], ijk[1], ijk[2]])
            if 1 <= lbl <= self.n_parcels:
                dist = float(np.linalg.norm(xyz - self.centroids_mni[lbl - 1]))
                return (lbl - 1, self.parcel_names[lbl - 1], dist)
        dists = np.linalg.norm(self.centroids_mni - xyz[None, :], axis=1)
        idx = int(np.argmin(dists))
        return (idx, self.parcel_names[idx], float(dists[idx]))


def fetch_mica_mics_group_c0(
    scale: int = 200,
    cache_dir: str | Path = "data/atlases",
) -> dict[str, Any]:
    cache_path = Path(cache_dir) / f"mica_mics_C0_schaefer{scale}.npz"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing cached MICA-MICs structural connectome at {cache_path}. "
            "Ensure `data/atlases/` is linked or populated."
        )
    loaded = np.load(cache_path, allow_pickle=True)
    return {
        "cache_path": str(cache_path),
        "C0_full": loaded["C0_full"],
        "C0_cortical": loaded["C0_cortical"],
        "n_subjects": int(loaded["n_subjects"]),
        "raw_dim": int(loaded["raw_dim"]),
        "cortical_offset": int(loaded["cortical_offset"]),
        "subject_files": list(loaded["subject_files"]),
    }


def _spread_from_mni(
    atlas: VolumetricSchaefer200Atlas, mni: tuple[float, float, float], radius_mm: float
) -> tuple[int, str, float, list[int]]:
    xyz = np.asarray(mni, dtype=np.float64)
    p0, n0, d0 = atlas.map_mni_coord_to_parcel(xyz)
    dists = np.linalg.norm(atlas.centroids_mni - xyz[None, :], axis=1)
    spread = sorted(int(i) for i in np.flatnonzero(dists <= float(radius_mm)))
    if p0 not in spread:
        spread = [int(p0)] + spread
    return int(p0), n0, float(d0), spread


def get_ds006693_arm_parcels(atlas: VolumetricSchaefer200Atlas | None = None) -> dict[str, dict[str, Any]]:
    atlas = atlas or VolumetricSchaefer200Atlas()
    res: dict[str, dict[str, Any]] = {}
    for arm, spec in DS006693_MNI_TARGETS.items():
        p_tms, n_tms, d_tms, tms_spread = _spread_from_mni(atlas, spec["tms_mni"], spec["tms_radius_mm"])
        p_seed, n_seed, d_seed, seed_spread = _spread_from_mni(
            atlas, spec["network_seed_mni"], spec["network_radius_mm"]
        )
        res[arm] = {
            "arm": arm,
            "tms_mni": list(spec["tms_mni"]),
            "tms_primary_parcel": p_tms,
            "tms_primary_name": n_tms,
            "tms_dist_mm": round(d_tms, 2),
            "tms_spread_parcels": tms_spread,
            "network_seed_mni": list(spec["network_seed_mni"]),
            "network_primary_parcel": p_seed,
            "network_primary_name": n_seed,
            "network_dist_mm": round(d_seed, 2),
            "network_spread_parcels": seed_spread,
            "circuit_parcels": sorted(set(tms_spread) | set(seed_spread)),
        }
    return res


def get_v7_external_target_parcels(atlas: VolumetricSchaefer200Atlas | None = None) -> dict[str, Any]:
    atlas = atlas or VolumetricSchaefer200Atlas()
    out: dict[str, Any] = {"ds001927": {}}
    for site, spec in DS001927_MNI_TARGETS.items():
        p0, n0, d0, spread = _spread_from_mni(atlas, spec["mni"], spec["radius_mm"])
        out["ds001927"][site] = {
            "mni": list(spec["mni"]),
            "primary_parcel": p0,
            "primary_name": n0,
            "dist_mm": round(d0, 2),
            "spread_parcels": spread,
        }
    p80, n80, d80, spread80 = _spread_from_mni(atlas, DS008064_DLPFC_MNI, 20.0)
    out["ds008064"] = {
        "mni": list(DS008064_DLPFC_MNI),
        "primary_parcel": p80,
        "primary_name": n80,
        "dist_mm": round(d80, 2),
        "spread_parcels": spread80,
    }
    sp41: set[int] = set()
    prim41: list[int] = []
    for xyz in DS004101_T4P4_MNI:
        p, _, _, loc_sp = _spread_from_mni(atlas, xyz, 18.0)
        prim41.append(p)
        sp41.update(loc_sp)
    out["ds004101"] = {
        "mni_pair": [list(DS004101_T4P4_MNI[0]), list(DS004101_T4P4_MNI[1])],
        "primary_parcels": prim41,
        "spread_parcels": sorted(sp41),
    }
    out["ds000201"] = {"target_type": "whole_brain_global_arousal", "spread_parcels": list(range(200))}
    return out


def get_v8_external_target_parcels(atlas: VolumetricSchaefer200Atlas | None = None) -> dict[str, Any]:
    atlas = atlas or VolumetricSchaefer200Atlas()
    out: dict[str, Any] = {}

    p30, n30, d30, sp30 = _spread_from_mni(atlas, DS003037_DLPFC_MNI, DS003037_TARGET_RADIUS_MM)
    out["ds003037"] = {
        "target_type": "focal_5Hz_LH_DLPFC_rTMS",
        "reference": "Garza-Villarreal et al. (2021) Biol Psychiatry CNNI; Mir-Moghtadaei et al. (2015) Beam F3",
        "mni": list(DS003037_DLPFC_MNI),
        "radius_mm": DS003037_TARGET_RADIUS_MM,
        "primary_parcel": p30,
        "primary_name": n30,
        "dist_mm": round(d30, 2),
        "spread_parcels": sp30,
        "spread_parcel_names": [atlas.parcel_names[i] for i in sp30],
    }

    sp14: set[int] = set()
    prim14, prim14_names = [], []
    for xyz in DS001408_T4P4_MNI:
        p, nm, _, loc_sp = _spread_from_mni(atlas, xyz, DS001408_TARGET_RADIUS_MM)
        prim14.append(p)
        prim14_names.append(nm)
        sp14.update(loc_sp)
    sp14_sorted = sorted(sp14)
    out["ds001408"] = {
        "target_type": "focal_RH_T4P4_bipolar_EEG_neurofeedback",
        "reference": "Dobrushina et al. (2020) Front Hum Neurosci 14:192",
        "mni_pair": [list(DS001408_T4P4_MNI[0]), list(DS001408_T4P4_MNI[1])],
        "radius_mm": DS001408_TARGET_RADIUS_MM,
        "primary_parcels": prim14,
        "primary_names": prim14_names,
        "spread_parcels": sp14_sorted,
        "spread_parcel_names": [atlas.parcel_names[i] for i in sp14_sorted],
    }

    sp40: set[int] = set()
    seeds_out: dict[str, Any] = {}
    for sname, (xyz, rad) in DS004021_VISUOMOTOR_SEEDS_MNI.items():
        p, nm, dist, loc_sp = _spread_from_mni(atlas, xyz, rad)
        sp40.update(loc_sp)
        seeds_out[sname] = {
            "mni": list(xyz),
            "radius_mm": rad,
            "primary_parcel": p,
            "primary_name": nm,
            "dist_mm": round(dist, 2),
            "spread_parcels": loc_sp,
        }
    sp40_sorted = sorted(sp40)
    out["ds004021"] = {
        "target_type": "visuomotor_rotation_adaptation_circuit",
        "reference": "Standage/Nashed/Flanagan/Gallivan (Cerebral Cortex 2023; Network Neuroscience 2025)",
        "seeds": seeds_out,
        "primary_parcel": seeds_out["LH_SM1_hand"]["primary_parcel"],
        "primary_name": seeds_out["LH_SM1_hand"]["primary_name"],
        "spread_parcels": sp40_sorted,
        "spread_parcel_names": [atlas.parcel_names[i] for i in sp40_sorted],
    }
    return out
