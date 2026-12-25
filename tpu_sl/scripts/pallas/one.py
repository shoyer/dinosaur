import sys
p=sys.argv[1]+'/dinosaur/semi_lagrangian_pallas.py'; s=open(p).read()
def rep(a,b,n=1):
  global s
  assert s.count(a)==n,(s.count(a),a[:80]); s=s.replace(a,b)
i=s.index("def _to_thinned_order("); j=s.index("#  ====",i)
s=s[:i]+'''def _lift_queries(
    x: jax.Array, segments: Sequence[_Segment], lift: _Lift
) -> jax.Array:
  """[level, lon, row] -> [row, m * p * 8, 128], ordered for thinned sources.

  In a row whose sources keep every q-th of n * q longitudes, longitude
  `i * q + r` moves to `r * n + i`, for i < n and r < q. This is done in the same
  transpose as the lift, since every transpose is slow.
  """
  pad = lift.m * _SUBLANES - x.shape[0]
  x = jnp.pad(x, [(0, pad), (0, 0), (0, 0)], mode='edge')
  parts = []
  for segment in segments:
    y = x[..., segment.start : segment.stop]
    kept_lanes = segment.kept_lons // lift.p
    y = y.reshape(
        (_SUBLANES, lift.m, kept_lanes, lift.p, -1) + y.shape[-1:]
    ).transpose(5, 1, 3, 0, 4, 2)
    parts.append(y.reshape(y.shape[0], lift.registers * _SUBLANES, lift.lanes))
  y = jnp.concatenate(parts)
  return jnp.pad(y, [(0, 0), (0, 0), (0, _LANES - lift.lanes)], mode='edge')


def _from_thinned_order(
    x: jax.Array, segments: Sequence[_Segment]
) -> jax.Array:
  """Undoes the reordering of longitudes by `_lift_queries` in [..., row, lon]."""
  parts = []
  for segment in segments:
    y = x[..., segment.start : segment.stop, :]
    if segment.kept_lons < y.shape[-1]:
      shape = y.shape[:-1] + (-1, segment.kept_lons)
      y = y.reshape(shape).swapaxes(-1, -2).reshape(y.shape)
    parts.append(y)
  return jnp.concatenate(parts, axis=-2)


'''+s[j:]
i=s.index("  lon, sin_lat, sigma = [\n      _to_thinned_order("); j=s.index("  lat_table = _latitude_table(grid, order, block.rows",i)
s=s[:i]+'''  kept_lons = _kept_lons(segments)
  lon_index = np.arange(n_lon, dtype=np.int32)[:, np.newaxis]
  arrival = lon_index // (n_lon // kept_lons)
  lat_bounds = lagrange_interpolation.lat_clamp_bounds(
      grid, lat_shift, order, sin_lat.dtype
  )
  queries = _Queries(
      lon=_lon_displacement(grid, lon, kept_lons, arrival),
      lat=jnp.clip(
          lagrange_interpolation.latitude_from_sin(sin_lat),
          *(jnp.asarray(x)[block.rows] for x in lat_bounds),
      ),
      sigma=sigma,
  )
'''+s[j:]
rep("_Queries(*(layout.lift(x) for x in queries))","_Queries(*(_lift_queries(x, segments, layout.lift) for x in queries))")
rep('''  return [
      _to_thinned_order(x, segments, inverse=True).swapaxes(2, 3)
      for x in results
  ]
''','''  return [_from_thinned_order(x, segments).swapaxes(2, 3) for x in results]
''')
open(p,'w').write(s)
