{{ config(severity='warn') }}
-- Venue-seasons with more missing exit velocities than usual. A warning, because these are
-- known and handled in modeling (see qa_ev_tracking), but they should never go unnoticed.
select *
from {{ ref('qa_ev_tracking') }}
where batted_balls >= {{ var('min_bbe_for_ev_check') }}
    and null_ev_share > {{ var('null_ev_share_warn') }}
