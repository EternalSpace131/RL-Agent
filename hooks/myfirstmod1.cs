using Modding;
using UnityEngine;
using System.Net.Sockets;
using System.Text;
using System.Collections.Generic;
using Newtonsoft.Json;
using HutongGames.PlayMaker;

namespace MyFirstMod
{
    public class MyFirstMod : Mod, ITogglableMod
    {
        private TcpClient socketClient;
        private NetworkStream stream;
        private float aiTimer = 0f;
        private const float aiStepInterval = 0.1f;

        private Vector3 prevBossPos;
        private Vector3 prevPlayerPos;
        private Vector3 prevBossVel = Vector3.zero;
        private Vector3 prevPlayerVel = Vector3.zero;

        public override void Initialize()
        {
            ConnectToPythonServer();
            ModHooks.HeroUpdateHook += OnHeroUpdate;
        }

        private void ConnectToPythonServer()
        {
            try
            {
                socketClient = new TcpClient("127.0.0.1", 54321);
                stream = socketClient.GetStream();
                Log("Connected to Python recorder.");
            }
            catch (System.Exception e)
            {
                Log($"Connection failed: {e.Message}");
            }
        }

        private void OnHeroUpdate()
        {
            if (stream == null || !socketClient.Connected) return;

            aiTimer += Time.unscaledDeltaTime;
            if (aiTimer < aiStepInterval) return;
            aiTimer = 0f;

            if (HeroController.instance == null || PlayerData.instance == null) return;

            GameObject boss = GameObject.Find("Hornet Boss 1");
            if (boss == null) return; // 只有Boss战才收集

            HealthManager hm = boss.GetComponent<HealthManager>();
            if (hm == null) return;

            // 坐标
            Vector3 bossPos = boss.transform.position;
            Vector3 playerPos = HeroController.instance.transform.position;

            // 速度
            Vector3 bossVel = (bossPos - prevBossPos) / aiStepInterval;
            Vector3 playerVel = (playerPos - prevPlayerPos) / aiStepInterval;

            // 加速度
            Vector3 bossAcc = (bossVel - prevBossVel) / aiStepInterval;
            Vector3 playerAcc = (playerVel - prevPlayerVel) / aiStepInterval;

            // 是否在地面
            bool onGround = HeroController.instance.cState.onGround;

            var gameState = new Dictionary<string, object>
            {
                ["in_boss_fight"] = hm.hp > 0,
                ["player_x"] = playerPos.x,
                ["player_y"] = playerPos.y,
                ["player_vx"] = playerVel.x,
                ["player_vy"] = playerVel.y,
                ["player_ax"] = playerAcc.x,
                ["player_ay"] = playerAcc.y,
                ["boss_x"] = bossPos.x,
                ["boss_y"] = bossPos.y,
                ["boss_vx"] = bossVel.x,
                ["boss_vy"] = bossVel.y,
                ["boss_ax"] = bossAcc.x,
                ["boss_ay"] = bossAcc.y,
                ["player_health"] = PlayerData.instance.health,
                ["on_ground"] = onGround,
                ["boss_hp"] = hm.hp,

                ["boss_state"] = -1
            };

            string json = JsonConvert.SerializeObject(gameState) + "\n";
            byte[] data = Encoding.UTF8.GetBytes(json);
            try { stream.Write(data, 0, data.Length); } catch { /* ignore */ }

            prevBossPos = bossPos;
            prevPlayerPos = playerPos;
            prevBossVel = bossVel;
            prevPlayerVel = playerVel;
        }

        public void Unload()
        {
            ModHooks.HeroUpdateHook -= OnHeroUpdate;
            stream?.Close();
            socketClient?.Close();
        }

        public override string GetVersion() => "0.0.1";
    }
}
