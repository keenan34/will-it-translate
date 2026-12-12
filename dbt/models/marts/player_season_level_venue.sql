-- Same counts split by venue, which the partial-pooled park effect needs.
select
    batter_id || '-' || season || '-' || env || '-' || venue_id as pslv_id,
    batter_id,
    season,
    level,
    env,
    venue_id,
    any_value(venue_name) as venue_name,
    {{ skill_counts() }}
from {{ ref('int_pitches') }}
group by batter_id, season, level, env, venue_id
