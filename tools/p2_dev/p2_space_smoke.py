#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys

import numpy as np

LOCAL_VERTICES = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]


def import_bempp(repo_path: str):
    sys.path.insert(0, repo_path)
    import bempp_cl.api
    from bempp_cl.api.operators.boundary import helmholtz, laplace, modified_helmholtz, sparse
    from bempp_cl.api.operators.far_field import helmholtz as far_field_helmholtz
    from bempp_cl.api.operators.potential import helmholtz as potential_helmholtz
    from bempp_cl.api.operators.potential import laplace as potential_laplace

    return {
        "api": bempp_cl.api,
        "boundary_helmholtz": helmholtz,
        "boundary_laplace": laplace,
        "boundary_modified_helmholtz": modified_helmholtz,
        "boundary_sparse": sparse,
        "far_field_helmholtz": far_field_helmholtz,
        "potential_helmholtz": potential_helmholtz,
        "potential_laplace": potential_laplace,
    }


def continuity_check(bempp_api, space):
    grid = space.grid
    fun = bempp_api.GridFunction(space, coefficients=np.arange(space.global_dof_count, dtype=float))
    max_jump = 0.0
    checked = 0

    for vertices, neighbors in zip(grid.edges.T, grid.edge_neighbors):
        if len(neighbors) != 2:
            continue
        v0 = [LOCAL_VERTICES[list(grid.elements[:, neighbors[0]]).index(v)] for v in vertices]
        v1 = [LOCAL_VERTICES[list(grid.elements[:, neighbors[1]]).index(v)] for v in vertices]
        points0 = np.array([[a + i / 5.0 * (b - a) for i in range(6)] for a, b in zip(*v0)])
        points1 = np.array([[a + i / 5.0 * (b - a) for i in range(6)] for a, b in zip(*v1)])
        values0 = fun.evaluate(neighbors[0], points0)
        values1 = fun.evaluate(neighbors[1], points1)
        max_jump = max(max_jump, float(np.max(np.abs(values0 - values1))))
        checked += 1

    print(f"P2_CONTINUITY edges_checked={checked} max_jump={max_jump:.3e}", flush=True)


def segment_check(bempp_api):
    cube = bempp_api.shapes.cube(h=0.4)
    p2_all = bempp_api.function_space(cube, "P", 2)
    p2_seg_open = bempp_api.function_space(cube, "P", 2, segments=[1], include_boundary_dofs=False)
    p2_seg_closed = bempp_api.function_space(cube, "P", 2, segments=[1], include_boundary_dofs=True)
    print(
        "P2_SEGMENTS "
        f"all={p2_all.global_dof_count} "
        f"open={p2_seg_open.global_dof_count} "
        f"closed={p2_seg_closed.global_dof_count}",
        flush=True,
    )


def build_spaces(bempp_api):
    grid = bempp_api.shapes.regular_sphere(0)
    spaces = {}
    for kind, degree in [("DP", 2), ("P", 2)]:
        space = bempp_api.function_space(grid, kind, degree)
        spaces[(kind, degree)] = space
        print(
            "SPACE "
            f"{kind}{degree} ndof={space.global_dof_count} "
            f"local_shape={space.local2global.shape} "
            f"identifier={space.identifier}",
            flush=True,
        )
    return grid, spaces


def quick_smoke(mods):
    bempp_api = mods["api"]
    sparse = mods["boundary_sparse"]
    laplace = mods["boundary_laplace"]

    _, spaces = build_spaces(bempp_api)

    grid = bempp_api.shapes.sphere(h=0.5)
    p2 = bempp_api.function_space(grid, "P", 2)
    continuity_check(bempp_api, p2)
    segment_check(bempp_api)

    wf_id = sparse.identity(p2, p2, p2).weak_form()
    print(f"IDENTITY_SHAPE {wf_id.shape}", flush=True)

    wf_slp = laplace.single_layer(p2, p2, p2, assembler="dense").weak_form()
    print(f"LAPLACE_SLP_SHAPE {wf_slp.shape}", flush=True)

    for _, space in spaces.items():
        print(f"QUICK_OK {space.identifier}", flush=True)


def extended_smoke(mods):
    bempp_api = mods["api"]
    sparse = mods["boundary_sparse"]
    laplace = mods["boundary_laplace"]
    helmholtz = mods["boundary_helmholtz"]
    modified_helmholtz = mods["boundary_modified_helmholtz"]
    potential_laplace = mods["potential_laplace"]
    potential_helmholtz = mods["potential_helmholtz"]
    far_field_helmholtz = mods["far_field_helmholtz"]

    quick_smoke(mods)

    grid = bempp_api.shapes.regular_sphere(0)
    scalar_spaces = {
        ("DP", 0): bempp_api.function_space(grid, "DP", 0),
        ("P", 1): bempp_api.function_space(grid, "P", 1),
        ("DP", 2): bempp_api.function_space(grid, "DP", 2),
        ("P", 2): bempp_api.function_space(grid, "P", 2),
    }

    for type0, space0 in scalar_spaces.items():
        for type1, space1 in scalar_spaces.items():
            sparse.identity(space0, space1, space1).weak_form()
        print(f"SPARSE_IDENTITY_OK {type0}", flush=True)

    for operator in [laplace.single_layer, laplace.double_layer, laplace.adjoint_double_layer]:
        for type0, space0 in scalar_spaces.items():
            for type1, space1 in scalar_spaces.items():
                operator(space0, space1, space1, assembler="dense").weak_form()
        print(f"BOUNDARY_LAPLACE_OK {operator.__name__}", flush=True)

    points = np.array([[2.0, 3.0], [2.0, 1.0], [1.0, 1.0]])

    for space_info in [("DP", 2), ("P", 2)]:
        space = scalar_spaces[space_info]
        fun = bempp_api.GridFunction(space, coefficients=np.random.rand(space.global_dof_count))

        for operator in [helmholtz.single_layer, helmholtz.double_layer, helmholtz.adjoint_double_layer]:
            operator(space, space, space, 2.5, assembler="dense").weak_form()
            print(f"BOUNDARY_HELMHOLTZ_OK {space_info} {operator.__name__}", flush=True)

        for operator in [
            modified_helmholtz.single_layer,
            modified_helmholtz.double_layer,
            modified_helmholtz.adjoint_double_layer,
        ]:
            operator(space, space, space, 2.5, assembler="dense").weak_form()
            print(f"BOUNDARY_MOD_HELMHOLTZ_OK {space_info} {operator.__name__}", flush=True)

        potential_laplace.single_layer(space, points).evaluate(fun)
        potential_laplace.double_layer(space, points).evaluate(fun)
        potential_helmholtz.single_layer(space, points, 2.5).evaluate(fun)
        potential_helmholtz.double_layer(space, points, 2.5).evaluate(fun)
        far_field_helmholtz.single_layer(space, points, 2.5).evaluate(fun)
        far_field_helmholtz.double_layer(space, points, 2.5).evaluate(fun)
        print(f"POTENTIAL_AND_FAR_FIELD_OK {space_info}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Docker-friendly smoke tests for DP2/P2 support in bempp-cl-wp2.")
    parser.add_argument(
        "--repo",
        default="/workspace/bempp-cl-wp2",
        help="Path to the editable bempp-cl checkout mounted inside Docker.",
    )
    parser.add_argument(
        "--mode",
        choices=("quick", "extended"),
        default="quick",
        help="quick: space-level and minimal operator checks; extended: broader scalar-operator coverage.",
    )
    args = parser.parse_args()

    mods = import_bempp(args.repo)
    print("IMPORT_OK", flush=True)

    if args.mode == "quick":
        quick_smoke(mods)
    else:
        extended_smoke(mods)


if __name__ == "__main__":
    main()
