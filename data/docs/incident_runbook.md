# Northwind Analytics Pipeline Incident Runbook

Northwind Analytics is a fictional company created for this demo.

## Severity levels

A Severity 1 incident means a regulatory or customer-facing report is late or wrong. Severity 1 incidents page the on-call data engineer immediately and require an update every 30 minutes.

## First response

Check the orchestration dashboard for the failed task, read the task log, and confirm whether upstream source files arrived. If the source is late, notify downstream consumers and pause dependent jobs.

## Reprocessing

Pipelines are idempotent, so a failed batch can be re-run for the same business date. Use the backfill parameter instead of editing tables manually.

## Post-incident review

A blameless post-incident review is written within five business days for every Severity 1 incident.
