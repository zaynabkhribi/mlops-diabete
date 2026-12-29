# Dépistage du diabète (projet MLOps)

Classification binaire : la patiente est-elle diabétique ?
Projet en binôme.

## Webhook Jenkins

1. Créer un job Pipeline, « Pipeline script from SCM », branche `*/develop`.
2. Cocher « GitHub hook trigger for GITScm polling ».
3. Exposer Jenkins : `ngrok http 8080`.
4. GitHub, Settings, Webhooks : `https://<adresse-ngrok>/github-webhook/`, type `application/json`, événement push.
