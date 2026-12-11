-- One row per player. Bio files are appended per ingest run, so dedupe on player_id.
select
    cast(player_id as bigint) as player_id,
    full_name,
    try_cast(birth_date as date) as birth_date,
    bats
from {{ raw_parquet('statsapi/people/*.parquet') }}
qualify row_number() over (partition by player_id order by birth_date nulls last) = 1
