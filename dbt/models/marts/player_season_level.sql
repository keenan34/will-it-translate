-- The modeling table: one row per (batter, season, env) with raw counts, never rates.
-- env is IL, PCL or MLB, so a hitter moved between AAA leagues mid-season gets two AAA rows.
-- Age is measured at the season's reference date (midpoint by default).
with counts as (
    select
        batter_id,
        season,
        level,
        env,
        {{ skill_counts() }}
    from {{ ref('int_pitches') }}
    group by all
)

select
    c.batter_id || '-' || c.season || '-' || c.env as psl_id,
    c.*,
    pl.full_name,
    pl.bats,
    round(
        date_diff(
            'day',
            pl.birth_date,
            strptime(c.season || '-' || '{{ var("age_reference_mmdd") }}', '%Y-%m-%d')::date
        ) / 365.25,
        2
    ) as age_mid
from counts as c
left join {{ ref('stg_players') }} as pl on c.batter_id = pl.player_id
