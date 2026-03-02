
import pygame, numpy as np, random, matplotlib.pyplot as plt
import time, pickle, os

# ─── 窗口 ─────────────────────────────────────────────────
GRID_SIZE    = 10
CELL_SIZE    = 60
MARGIN       = 2
INFO_WIDTH   = 300
WIN_W        = GRID_SIZE * CELL_SIZE + INFO_WIDTH
WIN_H        = GRID_SIZE * CELL_SIZE

# ─── 颜色 ─────────────────────────────────────────────────
WHITE=(255,255,255); BLACK=(0,0,0);   GRAY=(128,128,128)
LGRAY=(200,200,200); GREEN=(50,200,50); RED=(220,50,50)
BLUE=(50,100,220);   GOLD=(255,215,0); DBLUE=(20,30,80)
ORANGE=(255,140,0);  CYAN=(0,200,200); DGREEN=(0,120,0)

# ─── 格子 ─────────────────────────────────────────────────
EMPTY=0; WALL=1; TREASURE=2; TRAP=3; AGENT=4; EXIT=5

# ─── 动作 ─────────────────────────────────────────────────
ACTS   = [0,1,2,3]
ANAMES = ['↑ Up','↓ Down','← Left','→ Right']
ADELTA = [(-1,0),(1,0),(0,-1),(0,1)]

# ─── 超参数 ───────────────────────────────────────────────
LR      = 0.15
GAMMA   = 0.95
EPS0    = 1.0
EPS_MIN = 0.08
EPS_DEC = 0.994
MAX_EP  = 800

# ─── 奖励 ─────────────────────────────────────────────────
R_TREASURE = +10.0
R_EXIT     = +20.0
R_ALL      = +50.0   # 全宝藏额外奖励
R_TRAP     = -10.0
R_WALL     = -1.0
R_STEP     = -0.2
R_REVISIT  = -2.0    # 每次重复×次数


# ══════════════════════════════════════════════════════════
# 地图 —— 重新设计，保证所有目标可达
# ══════════════════════════════════════════════════════════
#
#  图例: W=墙, .=空, T=宝藏, X=陷阱, S=起点, E=出口
#
#  0  1  2  3  4  5  6  7  8  9
#  W  W  W  W  W  W  W  W  W  W   0
#  W  S  .  T  .  X  .  T  .  W   1
#  W  .  W  W  .  W  .  W  .  W   2
#  W  .  .  .  .  .  T  .  X  W   3
#  W  W  W  .  W  .  W  .  .  W   4
#  W  X  .  T  .  W  .  .  .  W   5
#  W  .  .  W  .  .  W  .  T  W   6
#  W  .  W  .  .  X  .  W  .  W   7
#  W  T  .  .  W  .  .  .  .  W   8
#  W  W  W  W  W  W  W  W  E  W   9  ← 出口在(9,8)
#
# 注意：出口放在第9行第8列，从(8,8)向下可到达
# ══════════════════════════════════════════════════════════

MAP_WALLS = [
    # 第2行内墙
    (2,2),(2,3),(2,5),(2,7),
    # 第4行
    (4,1),(4,2),(4,4),(4,6),
    # 第6行
    (6,3),(6,6),
    # 第7行
    (7,2),(7,7),
    # 第8行
    (8,4),
]
MAP_TREASURES = [(1,3),(1,7),(3,6),(5,3),(6,8),(8,1),(3,5)]
MAP_TRAPS     = [(1,5),(3,8),(5,1),(7,5)]
MAP_START     = (1,1)
MAP_EXIT      = (9,8)   # ← 底部边界内，从(8,8)向下可到达


class TreasureHuntEnv:
    def __init__(self):
        self.grid_size = GRID_SIZE
        self._build_map()

    def _build_map(self):
        g = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        # 四周边界 —— 只封左/右/上，底部留出口
        g[0,:]=WALL; g[:,0]=WALL; g[:,GRID_SIZE-1]=WALL
        # 底边：留出出口位置
        for c in range(GRID_SIZE):
            if c != MAP_EXIT[1]:
                g[GRID_SIZE-1][c] = WALL

        for (r,c) in MAP_WALLS:     g[r][c]=WALL
        for (r,c) in MAP_TREASURES: g[r][c]=TREASURE
        for (r,c) in MAP_TRAPS:     g[r][c]=TRAP
        g[MAP_EXIT]=EXIT

        self.treasure_positions = list(MAP_TREASURES)
        self.trap_positions     = list(MAP_TRAPS)
        self.num_treasures      = len(self.treasure_positions)
        self.start_pos          = MAP_START
        self.exit_pos           = MAP_EXIT
        self.base_grid          = g

    def reset(self):
        self.agent_pos           = list(self.start_pos)
        self.collected_treasures = set()
        self.visit_count         = {}
        self.steps               = 0
        self.total_reward        = 0.0
        self.done                = False
        self._inc(tuple(self.start_pos))
        return self._state()

    def _inc(self,pos):
        self.visit_count[pos]=self.visit_count.get(pos,0)+1

    def get_visit(self,pos):
        return self.visit_count.get(tuple(pos),0)

    def _state(self):
        mask=sum((1<<i)
                 for i,p in enumerate(self.treasure_positions)
                 if tuple(p) in self.collected_treasures)
        return (self.agent_pos[0], self.agent_pos[1], mask)

    def step(self, action):
        self.steps+=1
        dr,dc=ADELTA[action]
        nr,nc=self.agent_pos[0]+dr, self.agent_pos[1]+dc
        reward=R_STEP; info={'event':'move'}

        # 越界或撞墙
        if (nr<0 or nr>=GRID_SIZE or nc<0 or nc>=GRID_SIZE
                or self.base_grid[nr][nc]==WALL):
            self.total_reward+=R_WALL
            return self._state(), R_WALL, False, {'event':'wall'}

        self.agent_pos=[nr,nc]
        cell=self.base_grid[nr][nc]

        # 重复惩罚（累加）
        cnt=self.visit_count.get((nr,nc),0)
        if cnt>0: reward+=R_REVISIT*cnt
        self._inc((nr,nc))

        if cell==TRAP:
            reward+=R_TRAP; self.done=True; info['event']='trap'
        elif cell==TREASURE and (nr,nc) not in self.collected_treasures:
            self.collected_treasures.add((nr,nc))
            reward+=R_TREASURE; info['event']='treasure'
        elif cell==EXIT:
            reward+=R_EXIT
            if len(self.collected_treasures)==self.num_treasures:
                reward+=R_ALL; info['event']='exit_all'
            else:
                info['event']='exit'
            self.done=True

        if self.steps>=300: self.done=True; info['event']='timeout'

        self.total_reward+=reward
        return self._state(), reward, self.done, info

    def get_display_grid(self):
        d=self.base_grid.copy()
        for p in self.collected_treasures: d[p]=EMPTY
        d[self.agent_pos[0]][self.agent_pos[1]]=AGENT
        return d


# ══════════════════════════════════════════════════════════
# Q-Learning Agent
# ══════════════════════════════════════════════════════════
class QLAgent:
    def __init__(self):
        self.lr=LR; self.gamma=GAMMA
        self.epsilon=EPS0; self.eps_min=EPS_MIN; self.eps_dec=EPS_DEC
        self.q: dict={}
        self.ep_rewards=[]; self.ep_steps=[]; self.ep_hist=[]; self.n_ep=0
        self._lc={}   # loop counter

    def _Q(self,s):
        if s not in self.q: self.q[s]=np.zeros(4)
        return self.q[s]

    def reset_lc(self): self._lc={}

    def act(self,s,train=True):
        self._lc[s]=self._lc.get(s,0)+1
        if self._lc[s]>=3: return random.randrange(4)   # 死循环打破
        if train and random.random()<self.epsilon: return random.randrange(4)
        return int(np.argmax(self._Q(s)))

    def update(self,s,a,r,ns,done):
        q=self._Q(s)[a]
        tgt=r if done else r+self.gamma*np.max(self._Q(ns))
        self.q[s][a]+=self.lr*(tgt-q)

    def decay(self):
        self.epsilon=max(self.eps_min,self.epsilon*self.eps_dec)
        self.ep_hist.append(self.epsilon)

    def save(self,p):
        with open(p,'wb') as f: pickle.dump({'q':self.q,'eps':self.epsilon},f)
        print(f"[保存] → {p}")

    def load(self,p):
        if not os.path.exists(p): return False
        with open(p,'rb') as f: d=pickle.load(f)
        self.q=d['q']; self.epsilon=d.get('eps',EPS_MIN)
        print(f"[加载] {len(self.q)} 个状态"); return True


# ══════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════
class UI:
    def __init__(self):
        pygame.init()
        self.scr=pygame.display.set_mode((WIN_W,WIN_H))
        pygame.display.set_caption("Q-Learning 寻宝 v3 — CDS524")
        self.clk=pygame.time.Clock()
        self.fl=pygame.font.SysFont('Arial',20,bold=True)
        self.fm=pygame.font.SysFont('Arial',16)
        self.fs=pygame.font.SysFont('Arial',13)
        self._sprites()

    def _sprites(self):
        cs=CELL_SIZE-2*MARGIN
        # Agent
        self.sp_ag=pygame.Surface((cs,cs),pygame.SRCALPHA)
        pygame.draw.circle(self.sp_ag,BLUE,(cs//2,cs//2),cs//2-2)
        pygame.draw.circle(self.sp_ag,WHITE,(cs//2,cs//2),cs//4)
        # Treasure
        self.sp_tr=pygame.Surface((cs,cs),pygame.SRCALPHA)
        cx,cy=cs//2,cs//2; pts=[]
        for i in range(10):
            ang=i*36-90; r=(cs//2-3) if i%2==0 else cs//4
            pts.append((cx+int(r*np.cos(np.radians(ang))),
                        cy+int(r*np.sin(np.radians(ang)))))
        pygame.draw.polygon(self.sp_tr,GOLD,pts)
        # Trap
        self.sp_tp=pygame.Surface((cs,cs),pygame.SRCALPHA)
        pygame.draw.rect(self.sp_tp,RED,(0,0,cs,cs),border_radius=4)
        pygame.draw.line(self.sp_tp,WHITE,(5,5),(cs-5,cs-5),4)
        pygame.draw.line(self.sp_tp,WHITE,(cs-5,5),(5,cs-5),4)
        # Exit
        self.sp_ex=pygame.Surface((cs,cs),pygame.SRCALPHA)
        pygame.draw.rect(self.sp_ex,DGREEN,(0,0,cs,cs),border_radius=4)
        pygame.draw.rect(self.sp_ex,CYAN,(cs//4,cs//4,cs//2,cs//2))
        lb=pygame.font.SysFont('Arial',11,bold=True).render("EXIT",True,WHITE)
        self.sp_ex.blit(lb,(cs//2-lb.get_width()//2,4))
        # Wall
        self.sp_wa=pygame.Surface((cs,cs),pygame.SRCALPHA)
        pygame.draw.rect(self.sp_wa,GRAY,(0,0,cs,cs))
        pygame.draw.rect(self.sp_wa,(80,80,80),(0,0,cs,cs),2)

    def draw_grid(self,env):
        grid=env.get_display_grid()
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                x=c*CELL_SIZE+MARGIN; y=r*CELL_SIZE+MARGIN
                cs=CELL_SIZE-2*MARGIN; cell=grid[r][c]
                if cell==WALL:
                    self.scr.blit(self.sp_wa,(x,y))
                else:
                    heat=min(env.get_visit((r,c))*18,150)
                    bg=(35+heat,35,58)
                    pygame.draw.rect(self.scr,bg,(x,y,cs,cs))
                    if cell==TREASURE: self.scr.blit(self.sp_tr,(x,y))
                    elif cell==TRAP:   self.scr.blit(self.sp_tp,(x,y))
                    elif cell==EXIT:   self.scr.blit(self.sp_ex,(x,y))
                    elif cell==AGENT:  self.scr.blit(self.sp_ag,(x,y))
                    pygame.draw.rect(self.scr,(25,25,45),(x,y,cs,cs),1)
                if [r,c]==env.agent_pos:
                    pygame.draw.rect(self.scr,WHITE,(x-1,y-1,cs+2,cs+2),2)

    def draw_panel(self,env,agent,ep,mode):
        px=GRID_SIZE*CELL_SIZE
        pygame.draw.rect(self.scr,(15,20,40),(px,0,INFO_WIDTH,WIN_H))
        pygame.draw.line(self.scr,CYAN,(px,0),(px,WIN_H),2)
        y=10
        self.t(px+10,y,"Q-LEARNING 寻宝",self.fl,CYAN);       y+=26
        self.t(px+10,y,"CDS524 Assignment 1 v3",self.fs,GOLD);y+=30
        mc=GREEN if mode in('playing','trained') else ORANGE
        self.t(px+10,y,f"模式: {mode.upper()}",self.fm,mc);   y+=24
        self.t(px+10,y,f"回合: {ep}",      self.fm,WHITE);    y+=20
        self.t(px+10,y,f"步数: {env.steps}",self.fm,WHITE);   y+=20
        rc=GREEN if env.total_reward>=0 else RED
        self.t(px+10,y,f"奖励: {env.total_reward:.1f}",self.fm,rc); y+=24
        self.t(px+10,y,f"位置: {tuple(env.agent_pos)}",self.fm,WHITE); y+=20
        self.t(px+10,y,f"宝藏: {len(env.collected_treasures)}/{env.num_treasures}",
               self.fm,GOLD); y+=20
        self.t(px+10,y,f"ε = {agent.epsilon:.3f}",self.fm,ORANGE); y+=26

        self.t(px+10,y,"── Q 值 ──",self.fm,CYAN); y+=20
        s=env._state(); qv=agent._Q(s); best=int(np.argmax(qv))
        BL=140; BX=px+115
        for i,(nm,v) in enumerate(zip(ANAMES,qv)):
            col=GREEN if i==best else LGRAY; by=y+i*22
            pygame.draw.rect(self.scr,(30,30,50),(BX,by,BL,16))
            mid=BX+BL//2; nv=min(max(v/20,-1),1); fill=int(abs(nv)*BL//2)
            bc=GREEN if v>=0 else RED
            if v>=0: pygame.draw.rect(self.scr,bc,(mid,by,fill,16))
            else:    pygame.draw.rect(self.scr,bc,(mid-fill,by,fill,16))
            pygame.draw.line(self.scr,GRAY,(mid,by),(mid,by+16),1)
            self.t(px+10,by,f"{nm}: {v:+.1f}",self.fs,col)
        y+=4*22+12

        if len(agent.ep_rewards)>=5:
            avg=np.mean(agent.ep_rewards[-50:])
            self.t(px+10,y,f"近50回均奖励: {avg:.1f}",self.fs,WHITE); y+=18
        self.t(px+10,y,f"Q状态数: {len(agent.q)}",self.fs,WHITE); y+=24

        self.t(px+10,y,"── 图例 ──",self.fm,CYAN); y+=18
        for col,lb in [(BLUE,"Agent"),(GOLD,"宝藏 +10"),
                       (RED,"陷阱 -10"),(DGREEN,"出口 +20"),(GRAY,"墙壁")]:
            pygame.draw.rect(self.scr,col,(px+10,y,13,13))
            self.t(px+28,y-1,lb,self.fs,WHITE); y+=17
        y+=8
        self.t(px+10,y,"── 操作 ──",self.fm,CYAN); y+=18
        for ln in ["SPACE  暂停/继续观看","R  重置","S  保存","L  加载","ESC  退出"]:
            self.t(px+10,y,ln,self.fs,LGRAY); y+=16

    def draw_bar(self,ep,total):
        bw=GRID_SIZE*CELL_SIZE-20
        pygame.draw.rect(self.scr,GRAY,(10,WIN_H-28,bw,18))
        pygame.draw.rect(self.scr,GREEN,(10,WIN_H-28,int(bw*ep/total),18))
        self.t(10,WIN_H-52,f"训练: {ep}/{total} ({ep/total:.0%})",self.fm,WHITE)

    def overlay(self,msg,col=WHITE):
        s=self.fl.render(msg,True,col)
        bg=pygame.Surface((s.get_width()+24,s.get_height()+12),pygame.SRCALPHA)
        bg.fill((0,0,0,190))
        ox=(GRID_SIZE*CELL_SIZE-s.get_width())//2
        oy=(WIN_H-s.get_height())//2
        self.scr.blit(bg,(ox-12,oy-6)); self.scr.blit(s,(ox,oy))

    def t(self,x,y,msg,font,color):
        self.scr.blit(font.render(msg,True,color),(x,y))


# ══════════════════════════════════════════════════════════
# 主控制器
# ══════════════════════════════════════════════════════════
class Game:
    MDL='treasure_v3.pkl'

    def __init__(self):
        # 删除旧模型，强制重新训练
        if os.path.exists(self.MDL):
            os.remove(self.MDL); print("[提示] 已删除旧模型，重新训练")
        self.env=TreasureHuntEnv()
        self.agent=QLAgent()
        self.ui=UI()
        self.ep=0; self.trained=False; self.mode='training'; self.state=None
        self.paused=False

    def events(self):
        for ev in pygame.event.get():
            if ev.type==pygame.QUIT: return False
            if ev.type==pygame.KEYDOWN:
                if ev.key==pygame.K_ESCAPE: return False
                elif ev.key==pygame.K_SPACE:
                    if self.mode=='playing': self.paused=not self.paused
                elif ev.key==pygame.K_r:
                    if self.mode=='playing':
                        self.state=self.env.reset(); self.agent.reset_lc()
                elif ev.key==pygame.K_s: self.agent.save(self.MDL)
                elif ev.key==pygame.K_l:
                    if self.agent.load(self.MDL):
                        self.trained=True; self.agent.epsilon=EPS_MIN
                        self._play()
        return True

    def _play(self):
        self.mode='playing'; self.state=self.env.reset(); self.agent.reset_lc()

    def train_step(self):
        for _ in range(10):
            if self.ep>=MAX_EP:
                self.trained=True; self.agent.epsilon=EPS_MIN
                self.agent.save(self.MDL); self._play(); return
            s=self.env.reset(); self.agent.reset_lc()
            while not self.env.done:
                a=self.agent.act(s,train=True)
                ns,r,done,_=self.env.step(a)
                self.agent.update(s,a,r,ns,done); s=ns
            self.agent.ep_rewards.append(self.env.total_reward)
            self.agent.ep_steps.append(self.env.steps)
            self.agent.decay(); self.agent.n_ep+=1; self.ep+=1

    def play_step(self):
        if self.paused: return
        if self.env.done:
            time.sleep(0.5)
            self.state=self.env.reset(); self.agent.reset_lc(); return
        a=self.agent.act(self.state,train=False)
        ns,r,done,info=self.env.step(a)
        ev=info.get('event','')
        if ev=='treasure':  print(f"  ★ 宝藏 +{R_TREASURE}")
        elif 'exit' in ev:  print(f"  🏁 出口! 总奖励={self.env.total_reward:.1f}")
        elif ev=='trap':    print(f"  ✗ 陷阱")
        elif ev=='timeout': print(f"  ⏰ 超时")
        self.state=ns

    def run(self):
        print("="*50)
        print("  Q-Learning 寻宝 v3  CDS524")
        print("  自动开始训练 800 回合，请稍候…")
        print("  训练完成后自动开始播放")
        print("="*50)
        self.env.reset(); running=True
        while running:
            running=self.events()
            if   self.mode=='training': self.train_step()
            elif self.mode=='playing':
                self.play_step(); self.ui.clk.tick(5)

            self.ui.scr.fill(DBLUE)
            self.ui.draw_grid(self.env)
            pm=self.mode if self.mode!='idle' else('trained' if self.trained else 'idle')
            self.ui.draw_panel(self.env,self.agent,self.ep,pm)

            if self.mode=='training':
                self.ui.draw_bar(self.ep,MAX_EP)
                self.ui.overlay(f"训练中… {self.ep}/{MAX_EP}",ORANGE)
            elif self.env.done and self.mode=='playing':
                ok=self.env.total_reward>0
                self.ui.overlay("成功！🏆" if ok else "游戏结束",
                                GREEN if ok else RED)
            elif self.paused:
                self.ui.overlay("暂停 — SPACE继续",CYAN)

            pygame.display.flip()
            if self.mode!='playing': self.ui.clk.tick(30)

        pygame.quit()
        self.plot()

    def plot(self):
        if len(self.agent.ep_rewards)<10: return
        fig,ax=plt.subplots(2,2,figsize=(12,8))
        fig.suptitle('Q-Learning训练结果 v3',fontsize=13,fontweight='bold')
        ep=range(len(self.agent.ep_rewards))
        w=min(50,max(2,len(self.agent.ep_rewards)//10))
        for i,(data,title,c) in enumerate([
            (self.agent.ep_rewards,'回合奖励','steelblue'),
            (self.agent.ep_steps, '每回合步数','seagreen')]):
            a=ax[0][i]
            a.plot(ep,data,alpha=0.25,color=c,label='原始')
            ma=np.convolve(data,np.ones(w)/w,'valid')
            a.plot(range(w-1,len(ep)),ma,color='red',lw=2,label=f'{w}回合均值')
            a.set_title(title); a.legend(); a.grid(alpha=0.3)
        a=ax[1][0]
        a.plot(self.agent.ep_hist,color='darkorange',lw=2)
        a.fill_between(range(len(self.agent.ep_hist)),
                       self.agent.ep_hist,alpha=0.25,color='orange')
        a.set_title('探索率ε衰减'); a.grid(alpha=0.3)
        a=ax[1][1]
        cum=np.cumsum([1 if r>0 else 0 for r in self.agent.ep_rewards])
        a.plot(ep,cum,color='purple',lw=2)
        a.set_title('累计成功次数'); a.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('results_v3.png',dpi=150,bbox_inches='tight')
        print("[图表] 已保存 → results_v3.png"); plt.show()


if __name__=='__main__':
    Game().run()
