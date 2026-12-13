-- One row per pitch, both levels. Raw strings are cast here and every per-pitch flag the
-- marts need is derived here, so the metric definitions live in exactly one place.
--
-- Conventions (also in CLAUDE.md):
--   PA       events not null, excluding non-PA events (baserunning outs, truncated PAs) and IBB
--   BB       unintentional walks only; IBB is removed from numerator and PA
--   swing    any swing, including foul tips and bunt attempts; automatic_* and pitchouts never
--   whiff    swinging strike, blocked swinging strike, missed bunt, foul tip (Savant convention)
--   zone     1-9 in, 11-14 out, null zone is neither
--   BIP      every ball in play (type X), tracked or not: the hard-hit% / barrel% denominator.
--            Untracked balls (~0.8% AAA, ~0.3% MLB, nearly all weak grounders) count as
--            neither hard-hit nor barrel. Exact for barrels; a mild assumption for hard-hit.
--   BBE      type X with a measured exit velocity (kept for reference)

with raw as (
    select 'mlb' as level, * from {{ raw_parquet('mlb/*/*.parquet') }}
    union all by name
    select 'aaa' as level, * from {{ raw_parquet('aaa/*/*.parquet') }}
),

typed as (
    select
        level,
        cast(game_pk as bigint) as game_pk,
        cast(game_date as date) as game_date,
        cast(game_year as integer) as season,
        cast(at_bat_number as integer) as at_bat_number,
        cast(pitch_number as integer) as pitch_number,
        cast(batter as bigint) as batter_id,
        cast(pitcher as bigint) as pitcher_id,
        stand,
        p_throws,
        home_team,
        away_team,
        inning_topbot,
        -- The away team bats in the top of an inning.
        case when inning_topbot = 'Top' then away_team else home_team end as bat_team,
        try_cast(zone as integer) as zone,
        description,
        events,
        type,
        bb_type,
        try_cast(launch_speed as double) as launch_speed,
        try_cast(launch_angle as double) as launch_angle,
        try_cast(launch_speed_angle as integer) as launch_speed_angle
    from raw
    where game_pk is not null
)

select
    level || '-' || game_pk || '-' || at_bat_number || '-' || pitch_number as pitch_id,
    *,
    description in (
        'swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip', 'foul_bunt',
        'missed_bunt', 'bunt_foul_tip', 'hit_into_play'
    ) as is_swing,
    description in (
        'swinging_strike', 'swinging_strike_blocked', 'missed_bunt', 'foul_tip'
    ) as is_whiff,
    coalesce(zone between 1 and 9, false) as in_zone,
    coalesce(zone between 11 and 14, false) as out_zone,
    events is not null
        and events not in ('truncated_pa', 'intent_walk', 'game_advisory', 'ejection')
        and events not like 'caught_stealing%'
        and events not like 'pickoff%'
        and events not like 'stolen_base%'
        and events not in ('wild_pitch', 'passed_ball', 'balk', 'other_advance')
        as is_pa,
    coalesce(events in ('strikeout', 'strikeout_double_play'), false) as is_k,
    coalesce(events = 'walk', false) as is_bb,
    coalesce(events = 'intent_walk', false) as is_ibb,
    coalesce(type = 'X', false) as is_bip,
    coalesce(type = 'X' and launch_speed is not null, false) as is_bbe,
    coalesce(type = 'X' and launch_speed >= {{ var('hard_hit_ev') }}, false) as is_hard_hit,
    coalesce(type = 'X' and launch_speed_angle = 6, false) as is_barrel
from typed
