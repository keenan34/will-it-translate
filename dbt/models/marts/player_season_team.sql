-- Plate appearances per (batter, season, level, batting team): who played for whom.
-- Used to define the Charlotte Knights cohort for projections.
select
    batter_id || '-' || season || '-' || level || '-' || bat_team as pst_id,
    batter_id,
    season,
    level,
    bat_team,
    count(*) filter (where is_pa) as pa
from {{ ref('stg_pitches') }}
group by batter_id, season, level, bat_team
