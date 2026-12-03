# Relative illumination

`relative_illumination_nominal.csv`: the relative illumination V(theta) of the PlaneWave DR-280 optics, the flux per
pixel from a uniform source at field angle `theta_deg` relative to its value on the optical axis, for the `beta` and
`rho` bands at 42 field angles each. It comes from a ray trace of the design optics; `rel_illum` is the mean over
`n_azimuths` azimuths (20 off axis), and `min` and `max` their range. The mean over the sensor is 0.862 in both bands.

This is the curve of the ArgusSim I five-year run (`telescope.relative_illumination_path =
"optics/relative_illumination_nominal.csv"`; paths relative to `argus_sim/data` resolve to the packaged files).
