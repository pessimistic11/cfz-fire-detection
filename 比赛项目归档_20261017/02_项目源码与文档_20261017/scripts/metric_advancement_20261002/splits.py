"""来源角色与任务图（交接版第9节）。

设来源 F0..F4（fold 即来源族编号）。
- 外层 o：训练来源 A=全部来源除 Fo。
- 内层 (o,i) i∈A：训练来源为全部来源除 Fo、Fi；内层评分只取 Fi。
- 检测 Dij（无序双排除）：三 seed 模型服务有向 (o=i,inner=j) 与 (o=j,inner=i) 两角色。
- 检测 Eo（单排除外层）：架构×3 seed。
语义头按有向角色执行：每分支 20 内层头 + 5 外层头 = 25；两分支 50 次。
检测每架构 10×3 Dij + 5×3 Eo = 45；两架构 90 次。
"""

from __future__ import annotations

from itertools import combinations

from . import protocol


def directed_inner_roles() -> list[dict]:
    """20个有向内层角色 (outer_o, inner_i, member_sources)。"""
    roles = []
    for o in range(5):
        for i in range(5):
            if i == o:
                continue
            members = [s for s in range(5) if s not in (o, i)]
            roles.append({
                "outer": o,
                "inner": i,
                "member_sources": members,
                "role_id": f"inner_o{o}_i{i}",
                "score_fold": i,
            })
    return roles


def outer_roles() -> list[dict]:
    """5个外层角色。"""
    return [
        {"outer": o, "member_sources": [s for s in range(5) if s != o], "role_id": f"outer_o{o}", "score_fold": o}
        for o in range(5)
    ]


def dij_tasks() -> list[dict]:
    """10个无序双排除集合，含训练成员数期望与服务的有向角色。"""
    tasks = []
    for i, j in combinations(range(5), 2):
        key = f"{i}{j}"
        members = [s for s in range(5) if s not in (i, j)]
        expected = protocol.EXPECTED_DIJ_TRAIN_COUNTS[key]
        tasks.append({
            "task_id": f"D{i}{j}",
            "excluded": [i, j],
            "member_sources": members,
            "expected_train_images": expected,
            "serves_roles": [f"inner_o{i}_i{j}", f"inner_o{j}_i{i}"],
        })
    return tasks


def eo_tasks() -> list[dict]:
    tasks = []
    for o in range(5):
        members = [s for s in range(5) if s != o]
        tasks.append({
            "task_id": f"E{o}",
            "excluded": [o],
            "member_sources": members,
            "expected_train_images": protocol.EXPECTED_EO_TRAIN_COUNTS[str(o)],
            "serves_roles": [f"outer_o{o}"],
        })
    return tasks


def semantic_task_graph() -> dict:
    """50次语义头拟合的有向任务清单。"""
    fits = []
    for branch in ("S8", "S16"):
        for role in directed_inner_roles():
            fits.append({
                "branch": branch,
                "fit_id": f"{branch}_{role['role_id']}",
                "kind": "inner",
                "outer": role["outer"],
                "inner": role["inner"],
                "member_sources": role["member_sources"],
                "score_fold": role["score_fold"],
            })
        for role in outer_roles():
            fits.append({
                "branch": branch,
                "fit_id": f"{branch}_{role['role_id']}",
                "kind": "outer",
                "outer": role["outer"],
                "inner": None,
                "member_sources": role["member_sources"],
                "score_fold": role["score_fold"],
            })
    return {
        "fits": fits,
        "n_inner": sum(1 for f in fits if f["kind"] == "inner"),
        "n_outer": sum(1 for f in fits if f["kind"] == "outer"),
        "n_total": len(fits),
    }


def detector_task_graph(arch: str) -> dict:
    """每架构 45 个训练任务（30 Dij + 15 Eo）。"""
    if arch not in ("yolo11n", "yolo11s"):
        raise protocol.ProtocolError(f"未知架构: {arch}")
    tasks = []
    for t in dij_tasks():
        for seed in protocol.SEEDS:
            tasks.append({
                "task_id": f"{'YN' if arch == 'yolo11n' else 'YS'}_{t['task_id']}_seed{seed}",
                "kind": "D",
                "arch": arch,
                "dij": t["task_id"],
                "excluded": t["excluded"],
                "member_sources": t["member_sources"],
                "seed": seed,
                "expected_train_images": t["expected_train_images"],
                "serves_roles": t["serves_roles"],
            })
    for t in eo_tasks():
        for seed in protocol.SEEDS:
            tasks.append({
                "task_id": f"{'YN' if arch == 'yolo11n' else 'YS'}_{t['task_id']}_seed{seed}",
                "kind": "E",
                "arch": arch,
                "eo": t["task_id"],
                "excluded": t["excluded"],
                "member_sources": t["member_sources"],
                "seed": seed,
                "expected_train_images": t["expected_train_images"],
                "serves_roles": t["serves_roles"],
            })
    return {"arch": arch, "tasks": tasks, "n_total": len(tasks)}


def verify_task_graph() -> dict:
    """任务图自检：数量、角色覆盖、成员数期望（不读图片）。"""
    problems = []

    sem = semantic_task_graph()
    if sem["n_total"] != 50 or sem["n_inner"] != 40 or sem["n_outer"] != 10:
        problems.append(f"语义任务数错误: {sem}")

    roles = {(r["outer"], r["inner"]) for r in directed_inner_roles()}
    if len(roles) != 20:
        problems.append(f"有向内层角色数错误: {len(roles)}")

    # 每个有向角色必须被恰好一个 Dij 覆盖，且该 Dij 的排除集合为 {o,i}
    dij_by_pair = {}
    for t in dij_tasks():
        dij_by_pair[tuple(sorted(t["excluded"]))] = t
    for r in directed_inner_roles():
        pair = tuple(sorted((r["outer"], r["inner"])))
        t = dij_by_pair.get(pair)
        if t is None:
            problems.append(f"角色 {r['role_id']} 无对应 Dij 任务")
        elif r["role_id"] not in t["serves_roles"]:
            problems.append(f"角色 {r['role_id']} 未被 {t['task_id']} 服务声明覆盖")
        if r["member_sources"] != t["member_sources"]:
            problems.append(f"角色 {r['role_id']} 与 {t['task_id']} 成员来源不一致")

    # Dij/Eo 训练数锚点
    for t in dij_tasks():
        if t["expected_train_images"] != protocol.EXPECTED_DIJ_TRAIN_COUNTS[t["task_id"].replace("D", "")]:
            problems.append(f"Dij {t['task_id']} 训练数锚点不符")
    for t in eo_tasks():
        if t["expected_train_images"] != protocol.EXPECTED_EO_TRAIN_COUNTS[t["task_id"].replace("E", "")]:
            problems.append(f"Eo {t['task_id']} 训练数锚点不符")

    det_counts = {}
    for arch in ("yolo11n", "yolo11s"):
        g = detector_task_graph(arch)
        det_counts[arch] = g["n_total"]
        if g["n_total"] != 45:
            problems.append(f"{arch} 任务数错误: {g['n_total']}")
        ids = [t["task_id"] for t in g["tasks"]]
        if len(set(ids)) != len(ids):
            problems.append(f"{arch} 任务ID重复")

    total_det = sum(det_counts.values())
    if total_det != 90:
        problems.append(f"检测任务总数错误: {total_det}")

    return {
        "ok": not problems,
        "problems": problems,
        "semantic": {"inner": sem["n_inner"], "outer": sem["n_outer"], "total": sem["n_total"]},
        "detector_by_arch": det_counts,
        "detector_total": total_det,
        "directed_inner_roles": len(roles),
        "dij_tasks": len(dij_tasks()),
        "eo_tasks": len(eo_tasks()),
    }


def member_member_counts(source_counts: dict[int, int]) -> dict:
    """给定每来源图数，计算各 Dij/Eo 训练图数，与冻结锚点比对。"""
    result = {}
    for t in dij_tasks():
        actual = sum(source_counts[s] for s in t["member_sources"])
        if actual != t["expected_train_images"]:
            result[t["task_id"]] = {"expected": t["expected_train_images"], "actual": actual}
    for t in eo_tasks():
        actual = sum(source_counts[s] for s in t["member_sources"])
        if actual != t["expected_train_images"]:
            result[t["task_id"]] = {"expected": t["expected_train_images"], "actual": actual}
    return result
