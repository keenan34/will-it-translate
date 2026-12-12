-- Savant must have pitch data for nearly every completed game.
select *
from {{ ref('qa_coverage') }}
where coverage < {{ var('min_game_coverage') }}
