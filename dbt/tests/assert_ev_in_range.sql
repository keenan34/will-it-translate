-- Exit velocity outside 0-125 mph is a tracking or parsing error.
select pitch_id, launch_speed
from {{ ref('stg_pitches') }}
where launch_speed < 0 or launch_speed > 125
