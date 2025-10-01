# Easy Config Demo Charm


A tiny charm showcasing the `validation_helpers` library and rich cross-field rules.


## Quickstart


```bash
charmcraft pack
juju add-model demo
juju deploy ./config-validate-demo_ubuntu@24.04-amd64.charm demo

juju config demo bucket="" credentials=""
juju config demo bucket=my.bucket credentials='{"type":"service_account"}'
juju config demo bucket=my.bucket credentials=app-secret-1
juju config demo storage-class=NEARLINE
juju config demo path=my/prefix
juju config demo legacy-credentials=old-id
juju config demo debug=true profile=production
juju config demo region=us-east1 bucket-region=us-west1
juju config demo cluster-name=my-cluster
juju config demo cluster-name=my-cluster2
``` 