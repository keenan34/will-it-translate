-- One row per (batter, season) with AAA and MLB exposure, for cohort and fold selection.
--   is_bridge_same: AAA and MLB PA in the same season
--   is_bridge_next: AAA PA this season and MLB PA next season. Validation folds use these:
--                   F1 = season 2024 (scored on MLB 2025), F2 = season 2025 (scored on 2026).
with by_season as (
    select
        batter_id,
        season,
        sum(pa) filter (where level = 'aaa') as aaa_pa,
        sum(pa) filter (where level = 'mlb') as mlb_pa
    from {{ ref('player_season_level') }}
    group by all
),

firsts as (
    select batter_id, min(season) filter (where mlb_pa > 0) as first_mlb_season
    from by_season
    group by all
)

select
    s.batter_id || '-' || s.season as cohort_id,
    s.batter_id,
    s.season,
    coalesce(s.aaa_pa, 0) as aaa_pa,
    coalesce(s.mlb_pa, 0) as mlb_pa,
    coalesce(nxt.mlb_pa, 0) as mlb_pa_next,
    coalesce(s.aaa_pa, 0) > 0 and coalesce(s.mlb_pa, 0) > 0 as is_bridge_same,
    coalesce(s.aaa_pa, 0) > 0 and coalesce(nxt.mlb_pa, 0) > 0 as is_bridge_next,
    f.first_mlb_season
from by_season as s
left join by_season as nxt on s.batter_id = nxt.batter_id and nxt.season = s.season + 1
left join firsts as f on s.batter_id = f.batter_id
