-- Share of completed scheduled games that Savant has pitch data for, per level-season.
with sched as (
    select level, season, game_pk from {{ ref('stg_games') }} where is_final
),

seen as (
    select distinct level, game_pk from {{ ref('stg_pitches') }}
)

select
    s.level,
    s.season,
    count(*) as games_final,
    count(seen.game_pk) as games_in_savant,
    round(count(seen.game_pk) / count(*), 4) as coverage
from sched as s
left join seen on s.level = seen.level and s.game_pk = seen.game_pk
group by all
