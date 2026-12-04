"""Persistent SSH console. Password exists only in getpass/auth memory."""
import argparse,getpass,hashlib,json,os,posixpath,shlex,stat,time
from pathlib import Path
import paramiko

p=argparse.ArgumentParser()
p.add_argument('--host',required=True);p.add_argument('--port',type=int,required=True)
p.add_argument('--remote-root',required=True);p.add_argument('--records',type=Path,required=True)
a=p.parse_args()
password=getpass.getpass('SSH password (memory only): ')
client=paramiko.SSHClient();client.load_system_host_keys()
client.set_missing_host_key_policy(paramiko.RejectPolicy())
client.connect(a.host,port=a.port,username='root',password=password,look_for_keys=False,allow_agent=False,timeout=20,auth_timeout=20)
del password
client.get_transport().set_keepalive(30)
fingerprint=hashlib.sha256(client.get_transport().get_remote_server_key().asbytes()).hexdigest()
sftp=client.open_sftp()
print(json.dumps({'connected':True,'host_key_sha256_hex':fingerprint}),flush=True)

def emit(record):
    record['recorded_at_unix']=time.time()
    with open(a.records/'operations_20261003.jsonl','a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    print(json.dumps(record,ensure_ascii=False),flush=True)
def execute(command):
    _,out,err=client.exec_command(command,timeout=180)
    stdout=out.read().decode('utf-8',errors='replace');stderr=err.read().decode('utf-8',errors='replace')
    return {'exit_code':out.channel.recv_exit_status(),'stdout':stdout,'stderr':stderr}
def remote_path(path):
    path=posixpath.normpath(path)
    if not path.startswith(a.remote_root.rstrip('/')+'/'):raise RuntimeError('Transfer path outside owned task root')
    return path
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
while True:
    try:line=input()
    except EOFError:break
    if not line.strip():continue
    try:
        cmd=json.loads(line);op=cmd['op']
        if op=='close':break
        if op=='exec':
            result=execute(cmd['command']);emit({'op':op,**result})
        elif op=='upload':
            source=Path(cmd['source']);target=remote_path(cmd['target'])
            try:sftp.lstat(target)
            except FileNotFoundError:pass
            else:raise RuntimeError('Upload target exists; refusing overwrite')
            parent=sftp.lstat(posixpath.dirname(target))
            if not stat.S_ISDIR(parent.st_mode):raise RuntimeError('Target parent must be a real directory')
            last=[time.monotonic()];started=time.monotonic()
            def progress(done,total):
                if time.monotonic()-last[0]>=10:
                    print(json.dumps({'upload_bytes':done,'total_bytes':total}),flush=True);last[0]=time.monotonic()
            sftp.put(str(source),target,callback=progress,confirm=True)
            expected=sha(source);r=execute('sha256sum -- '+shlex.quote(target))
            if r['exit_code'] or r['stdout'].split()[0]!=expected:raise RuntimeError('Uploaded SHA256 mismatch')
            emit({'op':op,'size_bytes':source.stat().st_size,'sha256':expected,'seconds':round(time.monotonic()-started,2),'target':target})
        elif op=='download':
            source=remote_path(cmd['source']);target=Path(cmd['target'])
            if target.exists():raise RuntimeError('Local recovery target exists')
            target.parent.mkdir(parents=True,exist_ok=True)
            r=execute('sha256sum -- '+shlex.quote(source))
            if r['exit_code']:raise RuntimeError('Remote download hash failed')
            expected=r['stdout'].split()[0];sftp.get(source,str(target))
            if sha(target)!=expected:raise RuntimeError('Recovered SHA256 mismatch')
            emit({'op':op,'target':str(target),'size_bytes':target.stat().st_size,'sha256':expected})
        else:raise RuntimeError('Unknown operation')
    except Exception as e:emit({'op':'ERROR','type':type(e).__name__,'message':str(e)[:300]})
sftp.close();client.close()
