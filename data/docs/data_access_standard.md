# Northwind Analytics Data Access Standard

Northwind Analytics is a fictional company created for this demo.

## Data classification

Data is classified as Public, Internal, Confidential or Restricted. Customer personal information is always Restricted.

## Access requests

Access to Confidential and Restricted data requires a ticket approved by the data owner. Access is granted to groups, never to individual users. Access reviews happen every quarter, and unused access is removed after 90 days.

## Masking

Restricted columns such as tax identifiers and dates of birth must be masked in non-production environments. Analysts receive tokenized values unless a documented business need is approved.

## Retention

Raw landing data is retained for 13 months. Curated reporting tables are retained for seven years to meet audit requirements.
