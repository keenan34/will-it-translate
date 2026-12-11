-- Pitches joined to their game (venue) and the home team's league, which sets the run
-- environment: IL, PCL or MLB. Savant's CSV carries neither venue nor league.
select
    p.*,
    g.venue_id,
    g.venue_name,
    t.env
from {{ ref('stg_pitches') }} as p
left join {{ ref('stg_games') }} as g
    on p.game_pk = g.game_pk and p.level = g.level
left join {{ ref('stg_teams') }} as t
    on g.home_team_id = t.team_id and g.season = t.season and g.level = t.level
