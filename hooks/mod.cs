using Modding;
using UnityEngine;
using System.Net.Sockets;
using System.IO;
using Newtonsoft.Json;
using System.Text;
using System.Collections.Generic;
using System;
using System.Reflection;

namespace MyFirstMod
{
    public class MyFirstMod : Mod, ITogglableMod
    {
        internal static MyFirstMod Instance;

        private TcpClient socketClient;
        private NetworkStream stream;
        private byte[] receiveBuffer = new byte[4096];
        private float aiTimer = 0f;
        private const float aiStepInterval = 0.1f;

        // 反射缓存
        private MethodInfo m_Move;
        private FieldInfo f_shadowDashTimer;
        private FieldInfo f_dashCooldownTimer;

        public override void Initialize()
        {
            Instance = this;
            Log("Mod Initialize - v0.0.41");

            var hcType = typeof(HeroController);
            var flags = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;

            try
            {
                // 缓存私有方法和字段
                m_Move = hcType.GetMethod("Move", BindingFlags.Instance | BindingFlags.NonPublic, null, new Type[] { typeof(float) }, null);
                f_shadowDashTimer = hcType.GetField("shadowDashTimer", flags);
                f_dashCooldownTimer = hcType.GetField("dashCooldownTimer", flags);

                if (m_Move == null || f_shadowDashTimer == null || f_dashCooldownTimer == null)
                {
                    Log("Error: Reflection failed to find some members.");
                }
            }
            catch (Exception e)
            {
                Log($"Reflection Exception: {e.Message}");
            }

            ConnectToPythonServer();
            ModHooks.HeroUpdateHook += OnHeroUpdate;
        }

        private void ConnectToPythonServer()
        {
            try
            {
                socketClient = new TcpClient();
                socketClient.Connect("127.0.0.1", 54321);
                stream = socketClient.GetStream();
                Log("Socket Connected.");
            }
            catch (Exception e)
            {
                Log($"Socket Connection Error: {e.Message}");
            }
        }

        private void OnHeroUpdate()
        {
            if (stream == null || !socketClient.Connected) return;

            try
            {
                aiTimer += Time.unscaledDeltaTime;
                if (aiTimer < aiStepInterval) return;
                aiTimer = 0f;

                if (HeroController.instance == null || PlayerData.instance == null) return;

                // 构造状态字典
                var gameState = new Dictionary<string, object>
                {
                    ["player_health"] = PlayerData.instance.health,
                    ["player_x"] = HeroController.instance.transform.position.x,
                    ["player_y"] = HeroController.instance.transform.position.y,
                    ["player_soul"] = PlayerData.instance.GetInt("MPCharge"),
                    ["can_cast"] = PlayerData.instance.GetInt("MPCharge") >= 33,
                    ["casting"] = HeroController.instance.cState.casting,
                    ["has_fireball"] = PlayerData.instance.GetBool("hasSpellFireball"),
                    ["has_shriek"] = PlayerData.instance.GetBool("hasSpellShriek"),
                    ["has_dive"] = PlayerData.instance.GetBool("hasSpellDive"),
                    ["accepting_input"] = !HeroController.instance.controlReqlinquished,
                    ["on_ground"] = HeroController.instance.cState.onGround,
                    ["on_wall"] = HeroController.instance.cState.wallSliding,
                    ["is_dashing"] = HeroController.instance.cState.dashing,
                    ["is_invulnerable"] = HeroController.instance.cState.invulnerable
                };

                // 获取 Boss 状态
                GameObject hornet = GameObject.Find("Hornet Boss 1");
                if (hornet != null)
                {
                    var hm = hornet.GetComponent<HealthManager>();
                    gameState["boss_hp"] = hm != null ? hm.hp : 0;
                    gameState["boss_x"] = hornet.transform.position.x;
                    gameState["boss_y"] = hornet.transform.position.y;
                }
                else
                {
                    gameState["boss_hp"] = 0;
                    gameState["boss_x"] = 0f;
                    gameState["boss_y"] = 0f;
                }

                // 读取计时器私有变量
                float shadowVal = f_shadowDashTimer != null ? (float)f_shadowDashTimer.GetValue(HeroController.instance) : -999f;
                float dashVal = f_dashCooldownTimer != null ? (float)f_dashCooldownTimer.GetValue(HeroController.instance) : -999f;

                gameState["shadow_dash_timer"] = shadowVal;
                gameState["dash_cooldown_timer"] = dashVal;
                gameState["can_dark_dash"] = PlayerData.instance.GetBool("hasDash") && dashVal <= 0f;

                // 序列化并发送
                string json = JsonConvert.SerializeObject(gameState);
                byte[] buffer = Encoding.UTF8.GetBytes(json);
                stream.Write(buffer, 0, buffer.Length);
            }
            catch (Exception e)
            {
                Log($"OnHeroUpdate Error: {e.Message}");
                CleanupConnection();
            }
        }

        private void CleanupConnection()
        {
            stream?.Close();
            socketClient?.Close();
            stream = null;
            socketClient = null;
        }

        public void Unload()
        {
            ModHooks.HeroUpdateHook -= OnHeroUpdate;
            CleanupConnection();
            Log("Mod Unloaded.");
        }

        public override string GetVersion() => "0.0.41";
    }
}