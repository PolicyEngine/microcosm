clean && r2 --stage materialize --feed "$FEED" --feed-sha256 "$FEED_SHA256" \
  --donor-snap-take-up "$DONOR_SNAP_TAKE_UP" \
  --county-facts "$COUNTY_FACTS" --county-facts-sha256 "$COUNTY_FACTS_SHA256" --sample-fraction 1.0 &&
solve &&
r2 --stage qa &&
r2 --stage finalize &&
clean && r2 --stage package --out "$RUN/release"
