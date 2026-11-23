import customtkinter as ctk
import torch
import numpy as np

from env import SpectrumEnvironment, D3QN, NUM_CHANNELS

# Theme setup for "Cyber Arctic" style
ctk.set_appearance_mode("dark")

class AegisTracker(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Project AEGIS - Cyber Arctic Interface")
        self.geometry("1000x500")
        self.configure(fg_color="#0F172A") # Deep dark background
        
        # Logic instances
        self.env = SpectrumEnvironment()
        self.model = D3QN()
        self.running = False
        
        self.setup_ui()
        
    def setup_ui(self):
        # Header
        self.header = ctk.CTkLabel(self, text="AEGIS SPECTRUM MONITOR", font=ctk.CTkFont(family="Inter", size=28, weight="bold"), text_color="#00F0FF")
        self.header.pack(pady=(30, 20))
        
        # Grid for channels
        self.channels_frame = ctk.CTkFrame(self, fg_color="#1E293B", corner_radius=15)
        self.channels_frame.pack(pady=10, padx=30, fill="x")
        
        self.channel_labels = []
        for i in range(NUM_CHANNELS):
            self.channels_frame.columnconfigure(i, weight=1)
            
            # Sub-frame for channel to allow borders easily
            ch_frame = ctk.CTkFrame(self.channels_frame, fg_color="#0F172A", border_width=2, border_color="#334155", corner_radius=10)
            ch_frame.grid(row=0, column=i, padx=10, pady=20, sticky="nsew")
            
            lbl = ctk.CTkLabel(ch_frame, text=f"CH {i}", width=80, height=80,
                               font=ctk.CTkFont(family="Inter", size=18, weight="bold"),
                               text_color="#94A3B8")
            lbl.pack(expand=True, fill="both")
            self.channel_labels.append(ch_frame)

        # Stats table
        self.stats_frame = ctk.CTkFrame(self, fg_color="#1E293B", corner_radius=15, height=80)
        self.stats_frame.pack(pady=20, padx=30, fill="x")
        
        font_stat = ctk.CTkFont(family="Inter", size=16, weight="bold")
        
        self.status_lbl = ctk.CTkLabel(self.stats_frame, text="STATUS: STANDBY", font=font_stat, text_color="#94A3B8")
        self.status_lbl.pack(side="left", padx=30, pady=20, expand=True)
        
        self.latency_lbl = ctk.CTkLabel(self.stats_frame, text="LATENCY: --ms", font=font_stat, text_color="#94A3B8")
        self.latency_lbl.pack(side="left", padx=30, pady=20, expand=True)
        
        self.reward_lbl = ctk.CTkLabel(self.stats_frame, text="REWARD: --", font=font_stat, text_color="#94A3B8")
        self.reward_lbl.pack(side="left", padx=30, pady=20, expand=True)
        
        self.action_lbl = ctk.CTkLabel(self.stats_frame, text="AI CHOICE: --", font=font_stat, text_color="#94A3B8")
        self.action_lbl.pack(side="left", padx=30, pady=20, expand=True)

        # Buttons
        self.btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.btn_frame.pack(pady=10)
        
        self.start_btn = ctk.CTkButton(self.btn_frame, text="INITIALIZE SIMULATION", 
                                       command=self.toggle_simulation,
                                       fg_color="#00F0FF", text_color="#0F172A", 
                                       hover_color="#06B6D4",
                                       font=ctk.CTkFont(family="Inter", size=14, weight="bold"),
                                       height=40, width=220, corner_radius=8)
        self.start_btn.pack(side="left", padx=15)
        
        self.step_btn = ctk.CTkButton(self.btn_frame, text="STEP FORWARD", 
                                      command=self.step_env,
                                      fg_color="#334155", text_color="#F8FAFC", 
                                      hover_color="#475569",
                                      font=ctk.CTkFont(family="Inter", size=14, weight="bold"),
                                      height=40, width=160, corner_radius=8)
        self.step_btn.pack(side="left", padx=15)
        
    def toggle_simulation(self):
        if self.running:
            self.running = False
            self.start_btn.configure(text="START SIMULATION", fg_color="#00F0FF", text_color="#0F172A", hover_color="#06B6D4")
        else:
            self.running = True
            self.start_btn.configure(text="HALT SIMULATION", fg_color="#F43F5E", text_color="#FFFFFF", hover_color="#E11D48")
            self.run_loop()
            
    def run_loop(self):
        if self.running:
            self.step_env()
            self.after(800, self.run_loop) # Step every 800ms
            
    def step_env(self):
        # Update spectrum state
        state = self.env.update_spectrum()
        state_tensor = torch.FloatTensor(state)
        
        # AI prediction
        q_values = self.model(state_tensor)
        action = torch.argmax(q_values).item()
        
        # Step env
        next_state, reward, collision, latency = self.env.step(action)
        
        # Update UI
        self.update_channels(state, action, collision)
        
        if collision:
            status_text = "STATUS: COLLISION DETECTED"
            status_color = "#F43F5E" # Rose / Danger
        else:
            status_text = "STATUS: TRANSMISSION SUCCESS"
            status_color = "#10B981" # Emerald / Success
            
        self.status_lbl.configure(text=status_text, text_color=status_color)
        self.latency_lbl.configure(text=f"LATENCY: {latency*1000:.1f}ms", text_color="#F8FAFC")
        self.reward_lbl.configure(text=f"REWARD: {reward}", text_color=status_color)
        self.action_lbl.configure(text=f"AI CHOICE: CH {action}", text_color="#00F0FF")
        
    def update_channels(self, state, action, collision):
        for i in range(NUM_CHANNELS):
            is_busy = state[i] == 1
            is_chosen = (i == action)
            
            # Defaults
            bg_color = "#0F172A"
            border_color = "#334155" # Default border
            
            if is_busy:
                # Primary User occupying channel
                bg_color = "#1E293B"
                border_color = "#475569" # Subtle dark
                
            if is_chosen:
                if collision:
                    bg_color = "#4C1D95" # Dark purple/red tint
                    border_color = "#F43F5E" # Neon red border
                else:
                    bg_color = "#064E3B" # Dark green tint
                    border_color = "#10B981" # Neon green border
                    
            self.channel_labels[i].configure(fg_color=bg_color, border_color=border_color)

if __name__ == "__main__":
    app = AegisTracker()
    app.mainloop()
