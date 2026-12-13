#!/bin/bash
# Resources used: no GPU, 16 GB RAM, up to 1 h wall time.
# Step 7: after the Gemma check, summarise it and rewrite the marked report + plots with the Gemma section.
exec $COMM_MSG_HOME/jobs/s7_report.sh gemma
