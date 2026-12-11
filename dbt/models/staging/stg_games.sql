-- Regular-season games from the MLB Stats API schedule. Venue and home team per game_pk.
select
    cast(game_pk as bigint) as game_pk,
    level,
    cast(season as integer) as season,
    cast(official_date as date) as official_date,
    status_code,
    status_code in ('F', 'O') as is_final,
    cast(venue_id as bigint) as venue_id,
    venue_name,
    cast(home_team_id as bigint) as home_team_id,
    cast(away_team_id as bigint) as away_team_id
from {{ raw_parquet('statsapi/games/*/*.parquet') }}
