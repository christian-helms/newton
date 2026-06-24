# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverImplicitMPM
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_sand_cube_on_plane(test, device):
    # Emits a cube of particles on the ground

    N = 4
    particles_per_cell = 3
    voxel_size = 0.5
    particle_spacing = voxel_size / particles_per_cell
    friction = 0.6
    dt = 0.04

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)

    # Register MPM custom attributes before adding particles
    SolverImplicitMPM.register_custom_attributes(builder)

    builder.add_particle_grid(
        pos=wp.vec3(0.5 * particle_spacing),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=N * particles_per_cell,
        dim_y=N * particles_per_cell,
        dim_z=N * particles_per_cell,
        cell_x=particle_spacing,
        cell_y=particle_spacing,
        cell_z=particle_spacing,
        mass=1.0,
        jitter=0.0,
        custom_attributes={"mpm:friction": friction},
    )
    builder.add_ground_plane()

    model: newton.Model = builder.finalize(device=device)

    state_0: newton.State = model.state()
    state_1: newton.State = model.state()

    options = SolverImplicitMPM.Config()
    options.grid_type = "dense"  # use dense grid as sparse grid is GPU-only
    options.voxel_size = voxel_size

    solver = SolverImplicitMPM(model, options)

    init_pos = state_0.particle_q.numpy()

    # Run a few steps
    for _k in range(25):
        solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
        state_0, state_1 = state_1, state_0

    # Checks the final bounding box corresponds to the expected collapse
    end_pos = state_0.particle_q.numpy()
    bb_min, bb_max = np.min(end_pos, axis=0), np.max(end_pos, axis=0)
    assert bb_min[model.up_axis] > -voxel_size
    assert voxel_size < bb_max[model.up_axis] < N * voxel_size

    assert np.all(bb_min > -N * voxel_size)
    assert np.all(bb_min < np.min(init_pos, axis=0))
    assert np.all(bb_max < 2 * N * voxel_size)

    # Checks that contact impulses are consistent
    impulses, impulse_positions, _collider_ids = solver.collect_collider_impulses(state_0)

    impulses = impulses.numpy()
    impulse_positions = impulse_positions.numpy()

    active_contacts = np.flatnonzero(np.linalg.norm(impulses, axis=1) > 0.01)
    contact_points = impulse_positions[active_contacts]
    contact_impulses = impulses[active_contacts]

    assert np.all(contact_points[:, model.up_axis] == 0.0)
    assert np.all(contact_impulses[:, model.up_axis] < 0.0)


def test_finite_difference_collider_velocity(test, device):
    """Test that finite-difference velocity mode correctly computes collider velocity.

    This test compares the two velocity modes with body_qd=0:
    - instantaneous mode: sees zero velocity (from body_qd), particles don't move with platform
    - finite_difference mode: computes velocity from position change, particles move with platform

    This directly validates that finite-difference mode correctly handles the case where
    body transforms are updated externally but body_qd doesn't reflect the actual motion.
    """
    voxel_size = 0.1
    particles_per_cell = 2
    particle_spacing = voxel_size / particles_per_cell
    dt = 0.02
    n_steps = 15

    # Platform moves in +X direction
    platform_vel_x = 0.5  # m/s

    def run_simulation(velocity_mode):
        """Run simulation with given velocity mode and return particle displacement."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y)

        # Register MPM custom attributes before adding particles
        SolverImplicitMPM.register_custom_attributes(builder)

        # Add particles resting on the platform
        builder.add_particle_grid(
            pos=wp.vec3(-0.05, 0.12, -0.05),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2 * particles_per_cell,
            dim_y=2 * particles_per_cell,
            dim_z=2 * particles_per_cell,
            cell_x=particle_spacing,
            cell_y=particle_spacing,
            cell_z=particle_spacing,
            mass=1.0,
            jitter=0.0,
            custom_attributes={"mpm:friction": 1.0},  # high friction
        )

        # Add a platform that particles rest on
        platform_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
        platform_mesh = newton.Mesh.create_box(
            0.5,
            0.1,
            0.5,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0)  # kinematic
        shape_cfg.margin = 0.02
        builder.add_shape_mesh(
            body=platform_body,
            mesh=platform_mesh,
            cfg=shape_cfg,
        )

        model = builder.finalize(device=device)

        state_0 = model.state()
        state_1 = model.state()

        options = SolverImplicitMPM.Config()
        options.voxel_size = voxel_size
        options.grid_type = "dense"
        options.collider_velocity_mode = velocity_mode

        solver = SolverImplicitMPM(model, options)

        init_mean_x = np.mean(state_0.particle_q.numpy()[:, 0])

        # Move platform with body_qd = 0
        for k in range(n_steps):
            t = (k + 1) * dt
            new_platform_x = platform_vel_x * t

            body_q_np = state_0.body_q.numpy()
            body_q_np[0] = (new_platform_x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            state_0.body_q.assign(body_q_np)

            # KEY: body_qd is ZERO - doesn't reflect actual motion
            body_qd_np = state_0.body_qd.numpy()
            body_qd_np[0] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            state_0.body_qd.assign(body_qd_np)

            solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
            state_0, state_1 = state_1, state_0

        end_mean_x = np.mean(state_0.particle_q.numpy()[:, 0])
        return end_mean_x - init_mean_x

    # Run with both modes
    displacement_instantaneous = run_simulation("instantaneous")
    displacement_finite_diff = run_simulation("finite_difference")

    # With instantaneous mode and body_qd=0, particles should barely move
    # (they see zero collider velocity, so no friction drag)
    test.assertLess(
        abs(displacement_instantaneous),
        0.02,
        f"instantaneous mode with body_qd=0 should show minimal particle movement, "
        f"but got {displacement_instantaneous:.3f}",
    )

    # With finite_difference mode, particles should move significantly
    # (velocity computed from position change)
    test.assertGreater(
        displacement_finite_diff,
        0.05,
        f"finite_difference mode should move particles with platform, "
        f"but displacement was only {displacement_finite_diff:.3f}",
    )

    # finite_difference should show significantly more movement than instantaneous
    test.assertGreater(
        displacement_finite_diff,
        displacement_instantaneous + 0.03,
        f"finite_difference ({displacement_finite_diff:.3f}) should show significantly more "
        f"movement than instantaneous ({displacement_instantaneous:.3f})",
    )


def _build_sand_cube_model(device, friction=0.6):
    """Build the same sand-cube-on-plane scene used by ``test_sand_cube_on_plane``."""
    N = 4
    particles_per_cell = 3
    voxel_size = 0.5
    particle_spacing = voxel_size / particles_per_cell

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle_grid(
        pos=wp.vec3(0.5 * particle_spacing),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=N * particles_per_cell,
        dim_y=N * particles_per_cell,
        dim_z=N * particles_per_cell,
        cell_x=particle_spacing,
        cell_y=particle_spacing,
        cell_z=particle_spacing,
        mass=1.0,
        jitter=0.0,
        custom_attributes={"mpm:friction": friction},
    )
    builder.add_ground_plane()
    return builder.finalize(device=device), voxel_size


def _run_sand_cube(model, voxel_size, grid_type, n_steps, *, max_active_cell_count=-1, collider_basis="Q1"):
    """Run ``n_steps`` of the sand-cube scene and return (solver, last_state_0, last_state_1)."""
    state_0 = model.state()
    state_1 = model.state()

    options = SolverImplicitMPM.Config()
    options.voxel_size = voxel_size
    options.grid_type = grid_type
    options.collider_basis = collider_basis
    options.max_active_cell_count = max_active_cell_count

    solver = SolverImplicitMPM(model, options)
    for _k in range(n_steps):
        solver.step(state_0, state_1, control=None, contacts=None, dt=0.04)
        state_0, state_1 = state_1, state_0
    return solver, state_0, state_1


def test_sparse_rebuildable_grid(test, device):
    """The rebuildable sparse grid must (a) match the standard sparse grid physically,
    (b) never overflow its capacity here, and (c) let a solve step be CUDA-graph captured."""
    if not device.is_cuda:
        test.skipTest("rebuildable sparse grid is CUDA-only")

    n_steps = 25
    capacity = 1 << 14  # generous for this small scene

    # Reference: standard sparse grid (re-allocated each step, not graph-capturable).
    model_ref, voxel_size = _build_sand_cube_model(device)
    _ref_solver, ref_state, _ = _run_sand_cube(model_ref, voxel_size, "sparse", n_steps, collider_basis="Q1")
    ref_pos = ref_state.particle_q.numpy()

    # Rebuildable sparse grid: fixed capacity, in-place topology refresh.
    model_reb, _ = _build_sand_cube_model(device)
    reb_solver, reb_state_0, reb_state_1 = _run_sand_cube(
        model_reb, voxel_size, "_sparse_rebuildable", n_steps, max_active_cell_count=capacity, collider_basis="Q1"
    )
    reb_pos = reb_state_0.particle_q.numpy()

    # (b) No capacity overflow during the run.
    status = int(reb_solver._grid_status.numpy()[0])
    test.assertEqual(status, 0, f"rebuildable grid reported overflow status {status} (capacity too small)")

    # (a) Parity with the standard sparse grid: same collapse, aggregate match within tolerance.
    test.assertEqual(ref_pos.shape, reb_pos.shape)
    np.testing.assert_allclose(np.min(reb_pos, axis=0), np.min(ref_pos, axis=0), atol=0.5 * voxel_size)
    np.testing.assert_allclose(np.max(reb_pos, axis=0), np.max(ref_pos, axis=0), atol=0.5 * voxel_size)
    np.testing.assert_allclose(np.mean(reb_pos, axis=0), np.mean(ref_pos, axis=0), atol=0.25 * voxel_size)

    # (c) A single solve step is CUDA-graph capturable on the (warmed) rebuildable solver.
    with wp.ScopedDevice(device):
        wp.synchronize_device(device)
        with wp.ScopedCapture() as capture:
            reb_solver.step(reb_state_0, reb_state_1, control=None, contacts=None, dt=0.04)
        wp.capture_launch(capture.graph)
        wp.synchronize_device(device)
    test.assertTrue(np.all(np.isfinite(reb_state_1.particle_q.numpy())), "captured step produced non-finite positions")


devices = get_test_devices()


class TestImplicitMPM(unittest.TestCase):
    pass


add_function_test(
    TestImplicitMPM, "test_sand_cube_on_plane", test_sand_cube_on_plane, devices=devices, check_output=False
)

add_function_test(
    TestImplicitMPM, "test_sparse_rebuildable_grid", test_sparse_rebuildable_grid, devices=devices, check_output=False
)

add_function_test(
    TestImplicitMPM,
    "test_finite_difference_collider_velocity",
    test_finite_difference_collider_velocity,
    devices=devices,
    check_output=False,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
