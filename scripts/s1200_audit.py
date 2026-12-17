"""Private notebook cell. Requires motor_files, pilot, Path, json and np."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from kaggle_secrets import UserSecretsClient
import boto3
from botocore.exceptions import ClientError


def audit_roster(ids):
    assert len(ids) == len(set(ids)) == 100
    secrets = UserSecretsClient()
    s3 = boto3.client('s3', region_name='us-east-1', aws_access_key_id=secrets.get_secret('access key').strip(), aws_secret_access_key=secrets.get_secret('secret access key').strip())

    def inspect_subject(subject):
        files, events, issues = {}, {'LR': [], 'RL': []}, []
        for name, key in motor_files(subject):
            try:
                timing = '/EVs/' in key
                get = s3.get_object if timing else s3.head_object
                obj = get(Bucket='hcp-openaccess', Key=key)
                n = obj['ContentLength']
                files[name] = [n, obj['ETag']]
                if not 0 < n <= (2**30 if name.endswith('bold.nii.gz') else 2**24):
                    issues.append('size')
                elif timing:
                    with obj['Body'] as stream:
                        rows = np.loadtxt(stream, ndmin=2)
                    if rows.shape != (2,3) or not np.isfinite(rows).all() or np.any(rows[:,1]<=0):
                        issues.append('timing')
                    else:
                        events[name[:2]].extend((a,b,name[3:-4]) for a,b,c in rows)
            except ClientError as e:
                issues.append(str(e.response['ResponseMetadata']['HTTPStatusCode']))
            except Exception as e:
                issues.append(type(e).__name__)
        for run in events.values():
            run.sort()
            if any(a+b>c for (a,b,_),(c,_,_) in zip(run,run[1:])):
                issues.append('overlap')
        return dict(files=files, events=events, issues=issues)

    with ThreadPoolExecutor(8) as pool:
        data = list(pool.map(inspect_subject, sorted(ids)))
    Path('private_audit.json').write_text(json.dumps(data))
    good = [x for x in data if not x['issues'] and len(x['files'])==16]
    print('audit_counts',len(good),sum(len(x['files']) for x in data),sum(v[0] for x in data for v in x['files'].values()))
    print('audit_issues',dict(Counter(e for x in data for e in x['issues'])))
    for key in [('LR',),('RL',),('LR','RL')]:
        orders = Counter(tuple(tuple(z[2] for z in x['events'][d]) for d in key) for x in good)
        print('audit_orders',len(key),len(orders),sorted(orders.values(),reverse=True)[:8])


def validate_images(ids):
    assert len(ids) == len(set(ids)) == 100
    from threadpoolctl import threadpool_limits
    def check(subject):
        try:
            return pilot(subject)
        except Exception as exc:
            return dict(passed=False, status="worker_error", problem=type(exc).__name__)
    results = []
    with threadpool_limits(1), ThreadPoolExecutor(2) as pool:
        for item in pool.map(check, sorted(ids)):
            results.append(item)
            if len(results) % 5 == 0:
                Path('private_qc.json').write_text(json.dumps(results))
                print('qc_progress', len(results), sum(r['passed'] for r in results), flush=True)
    print('qc_status', dict(Counter(r['status'] for r in results)))
    print('qc_objects', sum(r.get('objects', 0) for r in results))
