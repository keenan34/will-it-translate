-- Batted balls with no exit velocity, per venue-season. These are not missing at random:
-- untracked balls are mostly weak grounders, so dropping them pushes hard-hit% up at venues
-- with poor tracking. Surfaced here so the modeling step can handle it deliberately.
select
    level,
    season,
    venue_id,
    any_value(venue_name) as venue_name,
    count(*) as batted_balls,
    count(*) filter (where launch_speed is null) as null_ev,
    count(*) filter (where launch_speed is null and bb_type = 'ground_ball') as null_ev_grounders,
    round(count(*) filter (where launch_speed is null) / count(*), 4) as null_ev_share,
    round(null_ev_grounders / greatest(null_ev, 1), 3) as null_ev_ground_ball_share
from {{ ref('int_pitches') }}
where type = 'X'
group by level, season, venue_id
