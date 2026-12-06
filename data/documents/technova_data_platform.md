# TechNova Data Platform

The Data Platform Team, led by Karan Malhotra, runs two shared systems: Pulse and NovaLake.

## Pulse

Pulse is the event streaming platform of TechNova Solutions. Pulse is built on Apache Kafka. The RMA Portal and the QMS Portal publish events to Pulse whenever a return, a repair or a quality issue changes status. Rohan Das connected the RMA Portal to Pulse.

## NovaLake

NovaLake is the company data warehouse. NovaLake runs on Snowflake. Pulse feeds NovaLake, so every event from the portals also ends up in the warehouse. Imran Sheikh maintains NovaLake. Monthly quality reports for management are built from NovaLake.

## Monitoring

All TechNova portals are monitored with Grafana dashboards. The Data Platform Team owns the Grafana setup.
