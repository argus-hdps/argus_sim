# Enclosure seeing

`enclosure_seeing_20260401.csv`: the Argus design team's estimate (2026-04-01, at a 7 C enclosure setpoint) of the
seeing added by the ventilated entrance window and the air inside the enclosure, as percentiles of the FWHM (arcsec):
`combined_arcsec` is the total and `window_component_arcsec` and `stratification_component_arcsec` its two terms.
The survey draws one value per ratchet from `combined_arcsec`, caps it at `observatory.enclosure_seeing_clip_arcsec`
(0.35 arcsec) and adds it to the zenith site seeing as a 5/3-power sum (`observatory.seeing_model = "het"`).

This is the table of the ArgusSim I five-year run (`observatory.enclosure_seeing_path =
"site/enclosure_seeing_20260401.csv"`; paths relative to `argus_sim/data` resolve to the packaged files).
