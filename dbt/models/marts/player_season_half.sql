-- Counts per (batter, season, level, half) for split-half reliability. Halves are whole games
-- (game_pk parity), so the two halves never share a game: within-game streaks, opponents and
-- weather stay on one side, which keeps the reliability estimate honest.
select
    batter_id || '-' || season || '-' || level || '-' || (game_pk % 2) as psh_id,
    batter_id,
    season,
    level,
    cast(game_pk % 2 as integer) as half,
    {{ skill_counts() }}
from {{ ref('int_pitches') }}
group by batter_id, season, level, game_pk % 2
