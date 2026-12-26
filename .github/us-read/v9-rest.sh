clean && r2 --stage calibrate &&
r2 --stage qa &&
r2 --stage finalize &&
clean && r2 --stage package --out "$RUN/release"
