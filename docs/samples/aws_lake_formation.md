# AWS Lake Formation — Permissions Notes

## Overview
Lake Formation is a managed service that makes it easy to set up, secure, and manage a data lake
on AWS. It sits on top of Amazon S3 and AWS Glue and adds a fine-grained permission model.

## Permission Model

### Data lake permissions vs IAM permissions
Lake Formation uses **two layers** of access control:
1. **IAM policies** — traditional AWS identity-based policies that allow/deny API calls.
2. **Lake Formation permissions** — data-level grants on databases, tables, and columns.
   *Both* layers must allow an action for it to succeed (least-privilege intersection).

### Grant types
- **Database-level**: `CREATE_TABLE`, `ALTER`, `DROP`, `DESCRIBE`
- **Table-level**: `SELECT`, `INSERT`, `DELETE`, `ALTER`, `DROP`, `DESCRIBE`
- **Column-level**: `SELECT` on specific columns (column filter), useful for PII masking.
- **Row-level filters (RLS)**: Filter rows using SQL expressions tied to a principal.

### Principals
Principals can be:
- IAM users and roles
- AWS Organizations (applied to all accounts / OUs)
- Data lake administrators (bypass LF permissions — use sparingly)
- External accounts (cross-account grants via RAM)

## Common Pitfalls

### Glue Catalog resources
When you register an S3 location with Lake Formation, the underlying Glue Data Catalog
databases and tables become Lake Formation–managed. If you forget to grant `DESCRIBE` on the
database, users get a confusing "database not found" error even though the IAM role has S3 access.

### IAM passthrough mode (legacy)
If `UseOnlyIAMAccessControl` is set to true on a database, Lake Formation permissions are
bypassed — the old Glue/IAM behavior applies. This is enabled by default for databases created
before Lake Formation was turned on, which surprises many teams.

### Cross-account access
To share tables across accounts:
1. In the producer account: grant the consumer account principal `SELECT` on the table.
2. Consumer must accept the RAM resource share.
3. Consumer's IAM role also needs `lakeformation:GetDataAccess` and Glue permissions.

## Best Practices
- Avoid granting `Data lake administrator` broadly — it bypasses all LF permissions.
- Prefer tag-based access control (LF-TBAC) for large organizations.
- Always test with `aws lakeformation get-effective-permissions-for-path` to audit access.
- Use column-level security to mask SSN, DOB, and other PII fields.
- Enable CloudTrail + Lake Formation audit logs for compliance.
