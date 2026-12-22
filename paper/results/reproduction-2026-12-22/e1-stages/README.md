# E1 training corpus statistics

Stage duration in frames includes both endpoints. Quartiles use linear interpolation across annotated segments.
The common eligible frames use StageAnnotationIndex.matched_steps with max horizon 32.
A fixed target crosses a boundary when t + H exceeds the current segment end.
The endpoint offset histogram counts end - t on the same eligible frames.
These are unweighted dataset counts before sampler resampling. The all rows pool all stages.
