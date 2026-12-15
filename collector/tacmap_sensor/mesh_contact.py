import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _query_pad_contact(
    meshes: wp.array2d(dtype=wp.uint64), environments: wp.array(dtype=wp.int64),
    positions: wp.array2d(dtype=wp.vec3), orientations: wp.array2d(dtype=wp.vec4),
    starts: wp.array2d(dtype=wp.vec3), directions: wp.array2d(dtype=wp.vec3),
    max_distance: float, return_distance: float,
    hits: wp.array2d(dtype=wp.vec3), contact_depth: wp.array2d(dtype=float),
    first_target: wp.array2d(dtype=wp.int16),
):
    batch, pixel = wp.tid()
    env = environments[batch]
    start = starts[batch, pixel]
    direction = directions[batch, pixel]
    nearest = float(max_distance)
    target = int(-1)
    local_start = wp.vec3(0.0)
    local_direction = wp.vec3(0.0)
    for j in range(meshes.shape[1]):
        q = orientations[env, j]  # PhysX wxyz
        inverse_pose = wp.transform_inverse(wp.transform(positions[env, j], wp.quat(q[1], q[2], q[3], q[0])))
        origin = wp.transform_point(inverse_pose, start)
        ray = wp.transform_vector(inverse_pose, direction)
        forward = wp.mesh_query_ray(meshes[env, j], origin, ray, nearest)
        if forward.result and (target < 0 or forward.t < nearest):
            target = j
            nearest = forward.t
            local_start = origin
            local_direction = ray

    first_target[batch, pixel] = wp.int16(target)
    depth = float(wp.inf)
    hit_position = wp.vec3(wp.inf)
    if target >= 0:
        hit_position = start + nearest * direction
        # Probe from 0.1 mm before the forward hit in that same link's frame.
        # A nearer return on a neighbouring link must neither create nor veto a contact.
        back_start = local_start + (nearest - 0.0001) * local_direction
        back = wp.mesh_query_ray(meshes[env, target], back_start, -local_direction, return_distance)
        if back.result:
            depth = nearest
    hits[batch, pixel] = hit_position
    contact_depth[batch, pixel] = depth


def raycast_pad_contact(meshes, env_ids, positions, orientations, starts, directions, max_distance, return_distance):
    """Return forward hit positions, same-target contact depths and forward target indices."""
    device = starts.device
    hits = torch.empty_like(starts)
    depths = torch.empty(starts.shape[:2], device=device, dtype=starts.dtype)
    targets = torch.empty_like(depths, dtype=torch.int16)
    wp.launch(
        _query_pad_contact, dim=depths.shape,
        inputs=[meshes, wp.from_torch(env_ids, dtype=wp.int64), wp.from_torch(positions, dtype=wp.vec3),
                wp.from_torch(orientations, dtype=wp.vec4), wp.from_torch(starts, dtype=wp.vec3),
                wp.from_torch(directions, dtype=wp.vec3), max_distance, return_distance],
        outputs=[wp.from_torch(hits, dtype=wp.vec3), wp.from_torch(depths), wp.from_torch(targets)],
        device=str(device), stream=wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None,
    )
    return hits, depths, targets
