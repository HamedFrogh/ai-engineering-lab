# Access and Security Policy

## Accounts

All company tools use single sign-on through Okta. Multi-factor authentication is required for every account, and hardware security keys are required for anyone with production access.

## Production access

Engineers do not have standing write access to production. Access is requested through the access portal and approved by a second engineer. Approved access expires automatically after 8 hours.

In an emergency, the on-call engineer can use break-glass access. Every break-glass session is recorded and must be reviewed by the security team within 24 hours.

## Secrets

Secrets live in Vault. Never put secrets in code, tickets, chat or environment files that are committed to git. Service credentials are rotated every 90 days, and immediately if they might have been exposed.

## Laptops

Company laptops must have full-disk encryption turned on, install operating system updates within 14 days, and lock after 5 minutes of inactivity.

## Reporting

Report suspected phishing with the "Report phishing" button in your mail client. Report a lost or stolen laptop to security@northwind.example within one hour, so the device can be wiped remotely.
