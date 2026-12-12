{# Read every raw Parquet partition under raw_root/<subpath>. Columns can differ across files
   (empty windows keep only pitch_type), so union by name. #}
{% macro raw_parquet(subpath) -%}
read_parquet('{{ var("raw_root") }}/{{ subpath }}', union_by_name = true, hive_partitioning = false)
{%- endmacro %}

{# Numerator and denominator counts for the six target metrics, shared by the player-season
   marts. Inputs come from int_pitches. #}
{% macro skill_counts() -%}
    count(*) as pitches,
    count(*) filter (where is_pa) as pa,
    count(*) filter (where is_k) as k,
    count(*) filter (where is_bb) as bb,
    count(*) filter (where out_zone) as o_pitches,
    count(*) filter (where out_zone and is_swing) as o_swings,
    count(*) filter (where in_zone and is_swing) as z_swings,
    count(*) filter (where in_zone and is_swing and not is_whiff) as z_contacts,
    count(*) filter (where is_bip) as bip,
    count(*) filter (where is_bbe) as bbe,
    count(*) filter (where is_hard_hit) as hard_hit,
    count(*) filter (where is_barrel) as barrels
{%- endmacro %}
