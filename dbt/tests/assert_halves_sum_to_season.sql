-- The two halves must add back up to the full player-season-level counts.
with halves as (
    select batter_id, season, level, sum(pa) as pa, sum(bip) as bip, sum(o_pitches) as o_pitches
    from {{ ref('player_season_half') }}
    group by all
),

full_season as (
    select batter_id, season, level, sum(pa) as pa, sum(bip) as bip, sum(o_pitches) as o_pitches
    from {{ ref('player_season_level') }}
    group by all
)

select *
from halves as h
inner join full_season as f using (batter_id, season, level)
where h.pa != f.pa or h.bip != f.bip or h.o_pitches != f.o_pitches
