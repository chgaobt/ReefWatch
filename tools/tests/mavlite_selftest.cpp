// Standalone check of unreal/.../MavlinkLite.h (no Unreal needed); driven by test_mavlite.py.
//   mavlite_selftest encode          one "NAME hex" line per packet the sim sends
//   mavlite_selftest decode < hex    one packet (hex) per line in, the decoded fields out
#include "../../unreal/ReefWatchSim/Source/ReefWatchSim/MavlinkLite.h"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

using namespace RWMav;

static void PrintHex(const char* Name, const uint8_t* P, int N)
{
	std::printf("%s ", Name);
	for (int i = 0; i < N; ++i)
	{
		std::printf("%02x", P[i]);
	}
	std::printf("\n");
}

static int Encode()
{
	uint8_t Seq = 0, Pl[MAX_PAYLOAD], Pkt[MAX_PACKET];
	EncodeHeartbeat(Pl, MAV_TYPE_SUBMARINE, MAV_AUTOPILOT_INVALID, 0, 0, MAV_STATE_ACTIVE);
	PrintHex("HEARTBEAT", Pkt, Pack(Pkt, Seq, 2, 1, MSG_HEARTBEAT, Pl));
	EncodeAttitude(Pl, 123456, 0.0f, -0.25f, 1.5f, 0.0f, 0.01f, -0.2f);
	PrintHex("ATTITUDE", Pkt, Pack(Pkt, Seq, 2, 1, MSG_ATTITUDE, Pl));
	EncodeLocalPositionNed(Pl, 123456, -7.0f, 8.0f, 2.0f, 0.5f, -0.25f, 0.0f);
	PrintHex("LOCAL_POSITION_NED", Pkt, Pack(Pkt, Seq, 2, 1, MSG_LOCAL_POSITION_NED, Pl));
	EncodeCommandLong(Pl, 1, 1, CMD_COMPONENT_ARM_DISARM, 1.0f);
	PrintHex("COMMAND_LONG", Pkt, Pack(Pkt, Seq, 2, 1, MSG_COMMAND_LONG, Pl));
	EncodeCommandLong(Pl, 1, 1, CMD_MISSION_START, 0.0f);
	PrintHex("COMMAND_LONG", Pkt, Pack(Pkt, Seq, 2, 1, MSG_COMMAND_LONG, Pl));
	return 0;
}

static int Decode()
{
	FParser Parser;
	FMessage M;
	std::string Line;
	while (std::getline(std::cin, Line))
	{
		while (!Line.empty() && (Line.back() == '\r' || Line.back() == ' '))
		{
			Line.pop_back();
		}
		bool bGot = false;
		for (size_t i = 0; i + 1 < Line.size(); i += 2)
		{
			const uint8_t B = static_cast<uint8_t>(std::stoi(Line.substr(i, 2), nullptr, 16));
			if (Parser.Push(B, M))
			{
				bGot = true;
				break;
			}
		}
		if (!bGot)
		{
			std::printf("NONE bad=%u unknown=%u\n", Parser.BadCrc, Parser.Unknown);
			Parser.Reset();
			continue;
		}
		switch (M.MsgId)
		{
		case MSG_HEARTBEAT: { const FHeartbeat H = DecodeHeartbeat(M.Payload);
			std::printf("HEARTBEAT sys=%u custom_mode=%u type=%u base_mode=%u status=%u\n", M.SysId, H.CustomMode, H.Type, H.BaseMode, H.SystemStatus); break; }
		case MSG_SERVO_OUTPUT_RAW: { const FServoOutputRaw S = DecodeServoOutputRaw(M.Payload);
			std::printf("SERVO_OUTPUT_RAW %u %u %u %u\n", S.TimeUsec, S.Servo[0], S.Servo[1], S.Servo[2]); break; }
		case MSG_POSITION_TARGET_LOCAL_NED: { const FPositionTargetLocalNed T = DecodePositionTargetLocalNed(M.Payload);
			std::printf("POSITION_TARGET_LOCAL_NED %u %.4f %.4f %.4f %.4f %.4f %.4f %.4f %u %u\n", T.TimeBootMs, T.X, T.Y, T.Z, T.Vx, T.Vy, T.Vz, T.Yaw, T.TypeMask, T.Frame); break; }
		case MSG_NAMED_VALUE_INT: { const FNamedValueInt V = DecodeNamedValueInt(M.Payload);
			std::printf("NAMED_VALUE_INT %s %d\n", V.Name, V.Value); break; }
		case MSG_STATUSTEXT: { const FStatusText S = DecodeStatusText(M.Payload);
			std::printf("STATUSTEXT %u %s\n", S.Severity, S.Text); break; }
		case MSG_COMMAND_ACK: { const FCommandAck A = DecodeCommandAck(M.Payload);
			std::printf("COMMAND_ACK %u %u\n", A.Command, A.Result); break; }
		default:
			std::printf("OTHER %u\n", M.MsgId);
		}
	}
	return 0;
}

int main(int argc, char** argv)
{
	if (argc > 1 && std::strcmp(argv[1], "encode") == 0)
	{
		return Encode();
	}
	if (argc > 1 && std::strcmp(argv[1], "decode") == 0)
	{
		return Decode();
	}
	std::fprintf(stderr, "usage: mavlite_selftest encode|decode\n");
	return 2;
}
