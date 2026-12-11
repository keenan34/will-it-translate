-- League K% and uBB% from our pitches must match official totals within tolerance.
select *
from {{ ref('qa_reconciliation') }}
where abs(k_diff_pts) > {{ var('reconcile_tolerance_pts') }}
    or abs(ubb_diff_pts) > {{ var('reconcile_tolerance_pts') }}
