-- A season with far fewer pitches than its level's median season means a pull went wrong.
-- Needs three seasons for the median to mean anything.
with per_season as (
    select level, season, count(*) as pitches
    from {{ ref('stg_pitches') }}
    group by all
),

medians as (
    select level, median(pitches) as median_pitches, count(*) as n_seasons
    from per_season
    group by all
)

select p.*, m.median_pitches
from per_season as p
inner join medians as m using (level)
where m.n_seasons >= 3
    and p.pitches < (1 - {{ var('max_season_drop') }}) * m.median_pitches
