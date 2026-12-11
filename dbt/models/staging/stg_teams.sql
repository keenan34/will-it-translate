-- Team-seasons with their league. For AAA the league is the run environment:
-- 117 International League, 112 Pacific Coast League (the hitter-friendly one).
select
    cast(team_id as bigint) as team_id,
    level,
    cast(season as integer) as season,
    name,
    abbreviation,
    cast(league_id as bigint) as league_id,
    league_name,
    case
        when level = 'mlb' then 'MLB'
        when league_id = 117 then 'IL'
        when league_id = 112 then 'PCL'
    end as env
from {{ raw_parquet('statsapi/teams/*/*.parquet') }}
