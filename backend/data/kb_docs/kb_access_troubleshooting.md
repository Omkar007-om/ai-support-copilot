# KB-0003: Single Sign-On and Identity Access Triage Guide
*SYNTHETIC DEMO DOCUMENT - FOR EDUCATIONAL / PROTOTYPE USE ONLY*

## 1. Overview and Scope
This guide provides investigation workflows for user login failures, expired SAML assertion certificates, OAuth2 token rejection, and Active Directory authentication issues.

## 2. Initial Investigation Steps
1. Verify identity provider federation metadata. Check the expiration date of the x509 signing certificate configured in the SAML 2.0 consumer.
2. Inspect system clock synchronization. Ensure all application nodes and domain controllers are synchronized via NTP; clock skew exceeding 300 seconds will invalidate Kerberos and OAuth tickets.
3. Check Active Directory and LDAP directory service event logs for specific error codes (such as error 49 data 52e representing invalid credentials, or locked user accounts).
4. Verify multi-factor authentication (MFA) push notification service health. Test outbound connectivity to the Duo or Okta notification relay endpoints.
5. Review role-based access control (RBAC) policies in the identity vault to confirm the affected user retains required group memberships.

## 3. Escalation Procedures
- If SAML signing certificate rotation is required, escalate to the Identity & Access Management (IAM) security team.
- For mass account lockout incidents, notify Security Operations immediately.

## 4. Safety Constraints & Permissions
Any destructive actions such as resetting domain controller trusts, mass revoking employee security credentials, or altering directory schemas must be approved by the owner.
