-- Official hitting totals per level-season (sum of team totals), the reconciliation target.
select
    level,
    cast(season as integer) as season,
    sum(pa) as pa,
    sum(so) as so,
    sum(bb) as bb,
    sum(ibb) as ibb
from {{ raw_parquet('statsapi/team_hitting/*/*.parquet') }}
group by all
