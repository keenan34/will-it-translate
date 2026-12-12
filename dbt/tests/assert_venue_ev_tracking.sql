-- Fail on a tracking outage: a venue-season missing exit velocity on a large share of batted
-- balls. Routine misses are a warning (assert_venue_ev_tracking_warn), not a failure.
select *
from {{ ref('qa_ev_tracking') }}
where batted_balls >= {{ var('min_bbe_for_ev_check') }}
    and null_ev_share > {{ var('null_ev_share_error') }}
