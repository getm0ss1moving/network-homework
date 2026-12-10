"""聚合器集成测试：真实socket字节流，验证错轮、超时及quorum语义。"""
import concurrent.futures as cf
import socket
import threading
import time
import unittest
import torch
from federation import Federation,close_socket
from codec import compress_delta
from transport import send_message,recv_message
from common import state_hash

class FederationTests(unittest.TestCase):
    def experiment(self, specifications, timeout=.3, quorum=1):
        base={'x':torch.tensor([0.])}
        f=Federation.__new__(Federation);f.role='test';f.expected=set(specifications)
        f.peers={};f.pool=cf.ThreadPoolExecutor(max_workers=len(specifications));f.listener=socket.socket()
        threads=[]; downloads=[]; acks=[]
        def peer(sock,cid,options):
            try:
                cmd,_,received=recv_message(sock)
                downloads.append(received['wire_bytes'])
                if options.get('delay'):time.sleep(options['delay'])
                local={'x':torch.tensor([options.get('value',1.)])}
                body,_,_=compress_delta(local,base,'fp32')
                send_message(sock,{'type':'update','round':cmd['round']+options.get('round_offset',0),
                    'base_hash':cmd['base_hash'],'client_id':cid,'samples':options.get('samples',1),
                    'codec':'fp32'},body)
                _,_,ack_stats=recv_message(sock)
                acks.append(ack_stats['wire_bytes'])
            except (OSError,EOFError):pass
            finally:close_socket(sock)
        for cid,options in specifications.items():
            a,b=socket.socketpair();a.settimeout(1);b.settimeout(1)
            f.peers[cid]={'socket':a,'samples':options.get('samples',1)}
            t=threading.Thread(target=peer,args=(b,cid,options));t.start();threads.append(t)
        started=time.monotonic()
        try:
            state,stats=f.round(base,1,timeout=timeout,min_clients=quorum)
            elapsed=time.monotonic()-started
        finally:
            f.close()
            for t in threads:t.join()
        self.assertEqual(stats['download_wire_bytes'],sum(downloads))
        self.assertEqual(stats['ack_wire_bytes'],sum(acks))
        return base,state,stats,elapsed
    def test_invalid_quorum_rejected(self):
        f=Federation.__new__(Federation);f.expected={'client1'};f.peers={}
        for q in (0,-1,2):
            with self.assertRaises(ValueError):f.round({'x':torch.tensor([0.])},1,min_clients=q)
    def test_partial_deadline_renormalizes(self):
        _,state,stats,elapsed=self.experiment({'client1':{'value':2.,'samples':2},
            'client2':{'value':8.,'samples':1},'client3':{'delay':.8}},timeout=.3,quorum=2)
        self.assertEqual(state['x'].item(),4.)
        self.assertEqual(stats['participants'],['client1','client2'])
        self.assertEqual(stats['dropped'],['client3']);self.assertLess(elapsed,.65)
    def test_wrong_round_rejected(self):
        base,state,stats,_=self.experiment({'client1':{'round_offset':-1}},quorum=1)
        self.assertEqual(state_hash(base),state_hash(state));self.assertTrue(stats['skipped'])
    def test_zero_updates_preserves_model(self):
        base,state,stats,elapsed=self.experiment({'client1':{'delay':.6}},timeout=.2)
        self.assertEqual(state_hash(base),state_hash(state));self.assertTrue(stats['skipped'])
        self.assertEqual(stats['samples'],0);self.assertLess(elapsed,.5)
    def test_insufficient_quorum_preserves_model(self):
        base,state,stats,_=self.experiment({'client1':{'value':5.},'client2':{'delay':.6}},timeout=.2,quorum=2)
        self.assertEqual(state_hash(base),state_hash(state));self.assertTrue(stats['skipped'])

if __name__=='__main__':unittest.main()
