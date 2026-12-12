-- Every numerator must fit inside its denominator, so every rate lies in [0, 1].
select *
from {{ ref('player_season_level') }}
where k > pa
    or bb > pa
    or o_swings > o_pitches
    or z_contacts > z_swings
    or hard_hit > bip
    or barrels > bip
    or bbe > bip
    or pa > pitches
